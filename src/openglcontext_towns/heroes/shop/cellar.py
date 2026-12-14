"""The cellar's hall drawn from inside: its flagged floor, ashlar and brick walls, the groin vault on its piers and pilasters, the stairwell's lining and the stair, and the marks of damp.

The vault is the surface :meth:`~openglcontext_towns.heroes.shop.cellar_plan.CellarPlan.vault_height` describes, cut into a grid of quads over each bay; the stairwell's
hole is left open and lined in boards up to the storeroom's floor. Each arch has a rib of dressed stone along its underside. The sewer is in
:mod:`openglcontext_towns.heroes.shop.cellar_sewer` and the doors and the trap in :mod:`openglcontext_towns.heroes.shop.cellar_door`.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar
from openglcontext_towns.heroes.shop.cellar_plan import CellarPlan
from openglcontext_towns.heroes.shop.plan import Block, ShopPlan
from openglcontext_towns.parts import EYE
from openglcontext_towns.rng import Stream

__all__ = ['build_cellar_shell', 'build_hall', 'build_stair', 'face', 'wall_run']

UP = np.array([0.0, 1.0, 0.0])
DOWN = -UP
#: The height of the ashlar course at the foot of a wall, below the brick.
ASHLAR_HEIGHT = 1.0
#: How far a rib of dressed stone hangs below the vault's surface, and how wide it is.
RIB_DROP, RIB_WIDTH = 0.07, 0.3


def face(frame: Frame, material: str, corners: list[np.ndarray] | tuple[np.ndarray, ...], toward: np.ndarray, **keywords: object) -> None:
    """A quad ``p0 p1 p2 p3`` whose front side looks toward ``toward``; the corners are given in either winding."""
    p = [np.asarray(c, dtype='f8') for c in corners]
    normal = np.cross(p[1] - p[0], p[3] - p[0])
    if float(normal @ toward) < 0.0:
        p = [p[1], p[0], p[3], p[2]]
    frame.quad(material, *[tuple(c) for c in p], **keywords)  # type: ignore[arg-type]


def _breaks(low: float, high: float, steps: int, extra: tuple[float, ...] = ()) -> list[float]:
    """``steps`` equal divisions of ``low`` to ``high`` and every value of ``extra`` between them, sorted."""
    values = {low + (high - low) * k / steps for k in range(steps + 1)}
    values.update(v for v in extra if low + 1e-6 < v < high - 1e-6)
    return sorted(values)


def _vault(frame: Frame, plan: ShopPlan, cellar: CellarPlan) -> None:
    """The groin vaults over every bay, with the stairwell cut out of them."""
    steps = 8 if frame.detail == 0 else 4
    hx0, hx1, hz0, hz1 = plan.hatches['cellar']
    for x0, x1, z0, z1 in cellar.bays():
        xs = _breaks(x0, x1, steps, (hx0, hx1))
        zs = _breaks(z0, z1, steps, (hz0, hz1))
        for a, b in zip(xs, xs[1:]):
            for c, d in zip(zs, zs[1:]):
                if hx0 - 1e-6 <= (a + b) / 2.0 <= hx1 + 1e-6 and hz0 - 1e-6 <= (c + d) / 2.0 <= hz1 + 1e-6:
                    continue
                corners = [np.array([x, cellar.vault_height(x, z), z]) for x, z in ((a, c), (b, c), (b, d), (a, d))]
                face(frame, 'cellar_brick', corners, DOWN, u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, 1.0]))


def _ribs(frame: Frame, cellar: CellarPlan) -> None:
    """A rib of dressed stone along the underside of every arch: the edges of the bays, and the walls' edges at half width; none crosses the stairwell."""
    if frame.detail >= 2:
        return
    hall = cellar.rooms()['cellar']
    segments = 8 if frame.detail == 0 else 4
    half = RIB_WIDTH / 2.0
    x_lines = [hall.x0 + k * cellar.bay for k in range(round(hall.width / cellar.bay) + 1)]
    z_lines = [hall.z0 + k * cellar.bay for k in range(round(hall.depth / cellar.bay) + 1)]
    for x in x_lines:
        lo, hi = (x, x + half) if x == hall.x0 else (x - half, x) if x == hall.x1 else (x - half, x + half)
        for j in range(len(z_lines) - 1):
            _rib(frame, cellar, 'z', (lo, hi), z_lines[j], z_lines[j + 1], segments)
    for z in z_lines:
        lo, hi = (z, z + half) if z == hall.z0 else (z - half, z) if z == hall.z1 else (z - half, z + half)
        for i in range(len(x_lines) - 1):
            _rib(frame, cellar, 'x', (lo, hi), x_lines[i], x_lines[i + 1], segments)


def _rib(frame: Frame, cellar: CellarPlan, along: str, across: tuple[float, float], start: float, end: float, segments: int) -> None:
    """One rib running ``along`` ``'x'`` or ``'z'`` from ``start`` to ``end``, ``across`` the other coordinate's range, at the arch's height less the drop."""
    centre = (start + end) / 2.0
    lo, hi = across

    def point(t: float, side: float) -> np.ndarray:
        y = cellar.arch(t - centre) - RIB_DROP
        return np.array([side, y, t]) if along == 'z' else np.array([t, y, side])

    hx0, hx1, hz0, hz1 = cellar.shop.hatches['cellar']
    for k in range(segments):
        t0, t1 = start + (end - start) * k / segments, start + (end - start) * (k + 1) / segments
        middle = (t0 + t1) / 2.0
        if (along == 'x' and hx0 < middle < hx1 and lo < hz1 and hi > hz0) or (along == 'z' and hz0 < middle < hz1 and lo < hx1 and hi > hx0):
            continue
        bottom = [point(t0, lo), point(t0, hi), point(t1, hi), point(t1, lo)]
        face(frame, 'cellar_ashlar', bottom, DOWN, cell=1.0)
        if frame.detail >= 1:
            continue
        for side, outward in ((lo, -1.0), (hi, 1.0)):
            high0, high1 = point(t0, side) + np.array([0.0, RIB_DROP, 0.0]), point(t1, side) + np.array([0.0, RIB_DROP, 0.0])
            toward = np.array([outward, 0.0, 0.0]) if along == 'z' else np.array([0.0, 0.0, outward])
            face(frame, 'cellar_ashlar', [point(t0, side), point(t1, side), high1, high0], toward, cell=1.0)


def wall_run(frame: Frame, cellar: CellarPlan, origin: np.ndarray, along: np.ndarray, inward: np.ndarray, length: float, *, skip: tuple[float, float, float] | None = None) -> None:
    """A wall of the hall from ``origin`` (on the floor) ``length`` metres in direction ``along``, facing ``inward``: ashlar to a course's height and brick above it, up to the lunette under each bay's arch.

    ``skip`` is ``(s0, s1, head)``: an opening from ``s0`` to ``s1`` along the wall, from the floor to ``head`` above it, left open.
    """
    bay = cellar.bay
    count = round(length / bay)
    steps = 8 if frame.detail == 0 else 4
    floor = cellar.floor
    for j in range(count):
        centre = (j + 0.5) * bay
        extra = (skip[0], skip[1]) if skip else ()
        edges = _breaks(j * bay, (j + 1) * bay, steps, extra)
        for a, b in zip(edges, edges[1:]):
            if b - a < 1e-4:
                continue
            top_a, top_b = cellar.arch(a - centre), cellar.arch(b - centre)
            pa, pb = origin + along * a, origin + along * b
            opening = skip is not None and skip[0] - 1e-6 <= (a + b) / 2.0 <= skip[1] + 1e-6
            if not opening:
                _strip(frame, 'cellar_ashlar', pa, pb, floor, floor + ASHLAR_HEIGHT, inward, along)
            low = skip[2] if opening and skip else floor + ASHLAR_HEIGHT
            _slanted(frame, 'cellar_brick_dark', pa, pb, low, top_a + 0.05, top_b + 0.05, inward, along)


def _strip(frame: Frame, material: str, pa: np.ndarray, pb: np.ndarray, y0: float, y1: float, inward: np.ndarray, along: np.ndarray) -> None:
    corners = [pa * np.array([1, 0, 1]) + np.array([0.0, y0, 0.0]), pb * np.array([1, 0, 1]) + np.array([0.0, y0, 0.0]),
               pb * np.array([1, 0, 1]) + np.array([0.0, y1, 0.0]), pa * np.array([1, 0, 1]) + np.array([0.0, y1, 0.0])]
    face(frame, material, corners, inward, u_axis=along, cell=1.0)


def _slanted(frame: Frame, material: str, pa: np.ndarray, pb: np.ndarray, low: float, top_a: float, top_b: float, inward: np.ndarray, along: np.ndarray) -> None:
    """A quad standing on the wall line between ``pa`` and ``pb`` from the height ``low`` to the tops ``top_a`` and ``top_b``."""
    flat_a, flat_b = pa * np.array([1, 0, 1]), pb * np.array([1, 0, 1])
    corners = [flat_a + np.array([0.0, low, 0.0]), flat_b + np.array([0.0, low, 0.0]), flat_b + np.array([0.0, top_b, 0.0]), flat_a + np.array([0.0, top_a, 0.0])]
    if top_a - low < 1e-4 and top_b - low < 1e-4:
        return
    face(frame, material, corners, inward, u_axis=along, cell=1.0)


def _pier(frame: Frame, cellar: CellarPlan, block: Block) -> None:
    """A pier, pilaster or corner post in dressed stone: a plinth, the shaft and a capital the arches spring from."""
    x0, x1, z0, z1 = block.x0, block.x1, block.z0, block.z1
    floor, spring = cellar.floor, cellar.spring
    if frame.detail >= 2:
        frame.box('cellar_ashlar', np.array([x0, floor, z0]), EYE, (x1 - x0, spring - floor, z1 - z0), faces='xXzZ')
        return
    frame.box('cellar_ashlar', np.array([x0, floor, z0]), EYE, (x1 - x0, spring - floor, z1 - z0), faces='xXzZ', long_axis=1)
    grow = 0.05
    frame.box('cellar_ashlar', np.array([x0 - grow, floor, z0 - grow]), EYE, (x1 - x0 + 2 * grow, 0.22, z1 - z0 + 2 * grow), faces='xXyzZ')
    frame.box('cellar_ashlar', np.array([x0 - grow, spring - 0.14, z0 - grow]), EYE, (x1 - x0 + 2 * grow, 0.14, z1 - z0 + 2 * grow), faces='xXYzZ')


def _floor(frame: Frame, cellar: CellarPlan, stream: Stream) -> None:
    """The flagged floor, the drain channel down the middle aisle with its grate, the chalk ring before the altar and the scrapes before the sewer door."""
    hall = cellar.rooms()['cellar']
    y = cellar.floor
    under = 0.15
    frame.quad('cellar_flags', (hall.x0 - under, y, hall.z1 + under), (hall.x1 + under, y, hall.z1 + under), (hall.x1 + under, y, hall.z0 - under), (hall.x0 - under, y, hall.z0 - under), cell=2.0,
               u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    if frame.detail >= 2:
        return
    # the chalk ring on the flags before the altar: a 2 m square picture of a ring drawn once
    cx, cz = 0.0, hall.z0 + 1.65
    frame.quad('cellar_chalk', (cx - 1.0, y + 0.004, cz + 1.0), (cx + 1.0, y + 0.004, cz + 1.0), (cx + 1.0, y + 0.004, cz - 1.0), (cx - 1.0, y + 0.004, cz - 1.0),
               uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    # the drain: a stained groove from the sewer door to a grate, dark and wet
    door = cellar.sewer_door
    z_end = -7.6
    gx = door.centre
    frame.quad('cellar_stain', (gx - 0.1, y + 0.003, hall.z1), (gx + 0.1, y + 0.003, hall.z1), (gx + 0.1, y + 0.003, z_end), (gx - 0.1, y + 0.003, z_end))
    if frame.detail == 0:
        for k in range(6):
            z = z_end + 0.02 + k * 0.05
            bar(frame, 'cellar_iron_black', (gx - 0.12, y + 0.014, z), (gx + 0.12, y + 0.014, z), 0.016, 0.016)
    # the scrapes: pale arcs on the flags where the door's free edge sweeps, and the wet prints that lead from it
    if frame.detail == 0:
        hinge_x, hinge_z = door.x1 - 0.02, hall.z1 - 0.02
        radius = door.width - 0.06
        for k, (r, w, start) in enumerate(((radius, 0.012, 0.0), (radius - 0.07, 0.008, 0.1), (radius + 0.02, 0.006, 0.05))):
            steps = 16
            for i in range(steps):
                if (i + k) % 5 == 4:
                    continue
                a0, a1 = math.radians(88.0) * (start + (1 - start) * i / steps), math.radians(88.0) * (start + (1 - start) * (i + 1) / steps)
                p0 = np.array([hinge_x - r * math.cos(a0), y + 0.005, hinge_z - r * math.sin(a0)])
                p1 = np.array([hinge_x - r * math.cos(a1), y + 0.005, hinge_z - r * math.sin(a1)])
                out0 = np.array([-math.cos(a0), 0.0, -math.sin(a0)]) * w
                out1 = np.array([-math.cos(a1), 0.0, -math.sin(a1)]) * w
                face(frame, 'stone_warm', [p0 - out0, p1 - out1, p1 + out1, p0 + out0], UP)
        stream_prints = stream.child('prints')
        for k in range(9):
            z = hall.z1 - 0.8 - k * 0.55
            side = 0.11 if k % 2 else -0.11
            x = door.centre + side + stream_prints.child('x', k).uniform(-0.05, 0.05)
            fade = 1.0 - k / 11.0
            frame.quad('cellar_stain', (x - 0.07, y + 0.006, z + 0.17), (x + 0.07, y + 0.006, z + 0.17), (x + 0.07, y + 0.006, z - 0.17 * fade), (x - 0.07, y + 0.006, z - 0.17 * fade))


def _stairwell(frame: Frame, plan: ShopPlan, cellar: CellarPlan) -> None:
    """The boards that line the hole through the vault up to the storeroom's floor."""
    x0, x1, z0, z1 = plan.hatches['cellar']
    top = 0.02
    samples = np.linspace(0.0, 1.0, 9)
    low = {'x0': min(cellar.vault_height(x0, z0 + (z1 - z0) * t) for t in samples), 'x1': min(cellar.vault_height(x1, z0 + (z1 - z0) * t) for t in samples),
           'z0': min(cellar.vault_height(x0 + (x1 - x0) * t, z0) for t in samples), 'z1': min(cellar.vault_height(x0 + (x1 - x0) * t, z1) for t in samples)}
    inward = {'x0': np.array([1.0, 0.0, 0.0]), 'x1': np.array([-1.0, 0.0, 0.0]), 'z0': np.array([0.0, 0.0, 1.0]), 'z1': np.array([0.0, 0.0, -1.0])}
    sides = {'x0': ((x0, z0), (x0, z1)), 'x1': ((x1, z0), (x1, z1)), 'z0': ((x0, z0), (x1, z0)), 'z1': ((x0, z1), (x1, z1))}
    for side, ((ax, az), (bx, bz)) in sides.items():
        y = low[side] - 0.05
        face(frame, 'oak_weathered', [np.array([ax, y, az]), np.array([bx, y, bz]), np.array([bx, top, bz]), np.array([ax, top, az])], inward[side], cell=1.0)


def build_stair(frame: Frame, plan: ShopPlan) -> None:
    """The stair down from the storeroom: solid oak treads stepping from the cellar floor, a closed string on one side with a handrail on posts, and a dark path worn down the middle."""
    cellar = plan.cellar
    stair = cellar.stair
    x0, x1 = stair.x0, stair.x1
    floor = cellar.floor
    for n in range(1, stair.treads + 1):
        za, zb = stair.tread_z(n)
        top = stair.tread_top(n)
        frame.box('oak_weathered', np.array([x0, floor, zb]), EYE, (x1 - x0, top - floor, za - zb), faces='xXz', long_axis=2)
        frame.box('oak_mid', np.array([x0, top - 0.035, zb - 0.03]), EYE, (x1 - x0, 0.035, za - zb + 0.03), long_axis=0, faces='yYxXzZ')
    if frame.detail >= 2:
        return
    rail = 0.95
    a = np.array([x1 + 0.02, 0.0, stair.top])
    b = np.array([x1 + 0.02, floor + stair.rise, stair.foot])
    bar(frame, 'oak_dark', a + np.array([0.0, 0.1, 0.0]), b + np.array([0.0, 0.1, 0.0]), 0.04, 0.3)
    if frame.detail == 0:
        for k in range(0, stair.treads + 1, 3):
            z = stair.top - k * stair.going
            y = stair.tread_top(k) if k else 0.0
            frame.box('oak_dark', np.array([x1 + 0.0, y, z - 0.04]), EYE, (0.07, rail + 0.1, 0.07), long_axis=1)
        bar(frame, 'oak_mid', a + np.array([0.0, rail + 0.1, 0.0]), b + np.array([0.0, rail + 0.1, 0.0]), 0.07, 0.07)
        for n in range(1, stair.treads + 1, 2):
            za, zb = stair.tread_z(n)
            top = stair.tread_top(n)
            frame.quad('stain', (x0 + 0.2, top + 0.001, za), (x1 - 0.2, top + 0.001, za), (x1 - 0.2, top + 0.001, zb), (x0 + 0.2, top + 0.001, zb))


def _damp(frame: Frame, cellar: CellarPlan, stream: Stream) -> None:
    """Streaks of damp down the walls from the arches, moss at the foot of the walls and cobwebs in the corners of the vault."""
    if frame.detail >= 1:
        return
    hall = cellar.rooms()['cellar']
    floor = cellar.floor
    for k in range(10):
        s = stream.child('streak', k)
        side = k % 2
        z = s.uniform(hall.z0 + 0.4, hall.z1 - 0.8)
        x = hall.x0 + 0.01 if side == 0 else hall.x1 - 0.01
        toward = np.array([1.0, 0.0, 0.0]) if side == 0 else np.array([-1.0, 0.0, 0.0])
        top = cellar.vault_height(x, z) - 0.02
        length = s.uniform(0.7, 1.4)
        width = s.uniform(0.08, 0.2)
        face(frame, 'stain', [np.array([x, top - length, z - width]), np.array([x, top - length, z + width]), np.array([x, top, z + width * 1.4]), np.array([x, top, z - width * 1.4])],
             toward, fade=(0.0, 0.8))
    for k in range(6):
        s = stream.child('moss', k)
        z = s.uniform(hall.z0 + 0.6, hall.z1 - 1.0)
        side = k % 2
        x = hall.x0 + 0.012 if side == 0 else hall.x1 - 0.012
        toward = np.array([1.0, 0.0, 0.0]) if side == 0 else np.array([-1.0, 0.0, 0.0])
        w = s.uniform(0.2, 0.45)
        face(frame, 'stain', [np.array([x, floor, z - w]), np.array([x, floor, z + w]), np.array([x, floor + 0.35, z + w * 0.6]), np.array([x, floor + 0.35, z - w * 0.6])], toward, fade=(0.9, 0.0))
    for p in cellar.piers():
        if not p.name.startswith('pier') or int(p.name.split('-')[2]) % 2:
            continue
        capital = np.array([(p.x0 + p.x1) / 2.0, cellar.spring + 0.02, (p.z0 + p.z1) / 2.0])
        for j in range(5):
            a = j * 2 * math.pi / 5 + (p.x0 + p.z0)
            tip = capital + np.array([0.5 * math.cos(a), 0.18 + 0.07 * (j % 3), 0.5 * math.sin(a)])
            bar(frame, 'linen', capital + np.array([0.18 * math.cos(a), 0.0, 0.18 * math.sin(a)]), tip, 0.004, 0.004)


def build_hall(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The floor, walls, piers, vault and stairwell of the hall, and the marks of damp, at ``frame.detail``."""
    cellar = plan.cellar
    hall = cellar.rooms()['cellar']
    door = cellar.sewer_door
    _floor(frame, cellar, stream.child('floor'))
    wall_run(frame, cellar, np.array([hall.x0, 0.0, hall.z0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), hall.depth)
    wall_run(frame, cellar, np.array([hall.x1, 0.0, hall.z1]), np.array([0.0, 0.0, -1.0]), np.array([-1.0, 0.0, 0.0]), hall.depth)
    wall_run(frame, cellar, np.array([hall.x1, 0.0, hall.z0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), hall.width)
    wall_run(frame, cellar, np.array([hall.x0, 0.0, hall.z1]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), hall.width,
             skip=(door.x0 - hall.x0, door.x1 - hall.x0, door.head))
    for block in cellar.piers():
        _pier(frame, cellar, block)
    _vault(frame, plan, cellar)
    _ribs(frame, cellar)
    _stairwell(frame, plan, cellar)
    _damp(frame, cellar, stream.child('damp'))


def build_cellar_shell(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The hall, the stair and the sewer with its passage, at ``frame.detail``."""
    from openglcontext_towns.heroes.shop.cellar_sewer import build_sewer

    build_hall(frame, plan, stream.child('hall'))
    build_stair(frame, plan)
    build_sewer(frame, plan, stream.child('sewer'))
