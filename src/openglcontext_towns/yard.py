"""Yard furniture and planting: fences, a well, a trough, a cart, a haystack, a woodpile, trees."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.gothic import facing
from openglcontext_towns.parts import beam, gable_roof, prism
from openglcontext_towns.props import blob
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['fence', 'well', 'trough', 'cart', 'haystack', 'woodpile', 'tree', 'stone_wall', 'hitching_rail']

UP = np.array([0.0, 1.0, 0.0])


def fence(frame: Frame, a: Sequence[float], b: Sequence[float], *, height: float = 1.15, spacing: float = 2.1,
          stream: Stream | None = None, wood: str = 'oak_weathered') -> None:
    """A post-and-rail fence from ``a`` to ``b`` (x, z at ground level)."""
    a3, b3 = np.array([a[0], 0.0, a[1]]), np.array([b[0], 0.0, b[1]])
    length = float(np.linalg.norm(b3 - a3))
    count = max(1, round(length / spacing))
    for k in range(count + 1):
        p = a3 + (b3 - a3) * k / count
        lean = 0.0 if stream is None else stream.uniform(-0.04, 0.04)
        beam(frame, wood, p, p + np.array([lean, height, 0.0]), 0.12, 0.12, np.array([1.0, 0, 0]))
    for t in (0.42, 0.85):
        beam(frame, wood, a3 + UP * height * t, b3 + UP * height * t, 0.07, 0.1, UP)


def hitching_rail(frame: Frame, a: Sequence[float], b: Sequence[float]) -> None:
    a3, b3 = np.array([a[0], 0.0, a[1]]), np.array([b[0], 0.0, b[1]])
    for p in (a3, b3):
        beam(frame, 'oak_dark', p, p + UP * 1.1, 0.14, 0.14, np.array([1.0, 0, 0]))
    beam(frame, 'oak_dark', a3 + UP * 1.0, b3 + UP * 1.0, 0.1, 0.1, UP)


def stone_wall(frame: Frame, a: Sequence[float], b: Sequence[float], *, height: float = 1.2, thickness: float = 0.5,
               stone: str = 'stone_warm') -> None:
    """A dry-stone boundary wall with a capping course; ``a`` and ``b`` are (x, z)."""
    a3, b3 = np.array([a[0], 0.0, a[1]]), np.array([b[0], 0.0, b[1]])
    along = b3 - a3
    length = float(np.linalg.norm(along))
    if length < 1e-3:
        return
    u = along / length
    n = cross(u, UP)
    axes = np.stack([u, UP, n])
    frame.box(stone, a3 - n * thickness / 2, axes, (length, height, thickness), long_axis=None)
    frame.box('stone_dark', a3 - n * (thickness / 2 + 0.04) + UP * height, axes, (length, 0.14, thickness + 0.08))
    # a pier with a capstone at the start of each run
    pier = thickness + 0.25
    frame.box(stone, a3 - n * pier / 2 - u * pier / 2, axes, (pier, height + 0.3, pier), long_axis=None)
    frame.box('stone_dark', a3 - n * (pier / 2 + 0.05) - u * (pier / 2 + 0.05) + UP * (height + 0.3), axes, (pier + 0.1, 0.12, pier + 0.1))


#: The well-head: its outer and inner radius and the height of its rim, and the roof's eave height, metres.
WELL_OUTER, WELL_INNER, WELL_RIM, WELL_EAVE = 0.85, 0.6, 0.95, 2.5


def well(frame: Frame, x: float, z: float, stream: Stream) -> None:
    """A stone well-head with a timber frame, a windlass, a little roof and a bucket.

    The well-head is a wall with a rim, faced inside and out; four posts stand on the ground round it and carry plates
    along the roof's eaves, and the windlass turns between two cross beams.
    """
    sides = 12
    ring = [2 * math.pi * k / sides for k in range(sides)]

    def at(radius: float, angle: float, y: float) -> np.ndarray:
        return np.array([x + radius * math.cos(angle), y, z + radius * math.sin(angle)])

    centre = np.array([x, WELL_RIM, z])
    for a0, a1 in zip(ring, ring[1:] + [ring[0] + 2 * math.pi]):
        facing(frame, 'stone_blocks', [at(WELL_OUTER, a0, 0.0), at(WELL_OUTER, a1, 0.0), at(WELL_OUTER, a1, WELL_RIM), at(WELL_OUTER, a0, WELL_RIM)],
               centre + np.array([5.0 * math.cos((a0 + a1) / 2), 0.0, 5.0 * math.sin((a0 + a1) / 2)]), cell=2.0)
        facing(frame, 'stone_blocks', [at(WELL_INNER, a0, 0.3), at(WELL_INNER, a1, 0.3), at(WELL_INNER, a1, WELL_RIM), at(WELL_INNER, a0, WELL_RIM)],
               centre, cell=2.0)
        facing(frame, 'stone_dark', [at(WELL_INNER, a0, WELL_RIM), at(WELL_INNER, a1, WELL_RIM), at(WELL_OUTER, a1, WELL_RIM), at(WELL_OUTER, a0, WELL_RIM)],
               centre + np.array([0.0, 5.0, 0.0]), cell=2.0)
    frame.polygon('puddle', [at(WELL_INNER - 0.02, a, 0.55) for a in ring][::-1], u_axis=np.array([1.0, 0, 0]), v_up=np.array([0, 0, -1.0]))
    reach_x, reach_z = WELL_OUTER, 0.6
    for sx in (-1, 1):
        for sz in (-1, 1):
            beam(frame, 'oak_dark', np.array([x + sx * reach_x, 0.0, z + sz * reach_z]),
                 np.array([x + sx * reach_x, WELL_EAVE, z + sz * reach_z]), 0.14, 0.14, np.array([0, 0, 1.0]))
    for sz in (-1, 1):                                  # plates along the eaves, which the roof rests on
        beam(frame, 'oak_dark', np.array([x - reach_x - 0.1, WELL_EAVE, z + sz * reach_z]),
             np.array([x + reach_x + 0.1, WELL_EAVE, z + sz * reach_z]), 0.12, 0.14, np.array([0, 0, 1.0]))
    for sx in (-1, 1):                                  # cross beams the windlass turns in
        beam(frame, 'oak_dark', np.array([x + sx * reach_x, 2.0, z - reach_z]), np.array([x + sx * reach_x, 2.0, z + reach_z]),
             0.12, 0.14, np.array([1.0, 0, 0]))
    beam(frame, 'oak_mid', np.array([x - reach_x - 0.15, 2.0, z]), np.array([x + reach_x + 0.15, 2.0, z]), 0.12, 0.12, np.array([0, 0, 1.0]))
    gable_roof(frame, tile='roof_tile_brown', edge='oak_dark', x0=x - 1.0, x1=x + 1.0, z_back=z - 0.7, z_front=z + 0.7,
               y_eave=WELL_EAVE, ridge_axis='x', pitch=38, eave_over=0.25, gable_over=0.2, thick=0.07,
               ridge_cap='roof_tile_brown_ridge', cell=0.6)
    height = 0.7 * math.tan(math.radians(38))           # the gable ends are boarded in
    for end, outward in ((x - 1.0, -1.0), (x + 1.0, 1.0)):
        facing(frame, 'oak_dark', [np.array([end, WELL_EAVE, z - 0.7]), np.array([end, WELL_EAVE, z + 0.7]), np.array([end, WELL_EAVE + height, z]),
                                   np.array([end, WELL_EAVE + height, z])], np.array([end + outward * 5.0, WELL_EAVE, z]), cell=2.0)
    prism(frame, 'oak_mid', (x + 0.3, 1.2, z + 0.05), 0.14, 0.22, sides=8, radius_top=0.18)
    beam(frame, 'iron', np.array([x + 0.3, 1.42, z + 0.05]), np.array([x + 0.3, 2.0, z]), 0.02, 0.02, np.array([1.0, 0, 0]))


def trough(frame: Frame, x: float, z: float, length: float = 2.0, angle: float = 0.0, wood: str = 'oak_dark') -> None:
    """A water trough: a hollowed timber box with water in it."""
    c, s = math.cos(angle), math.sin(angle)
    axes = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    origin = np.array([x, 0.0, z]) - axes[0] * length / 2 - axes[2] * 0.3
    frame.box(wood, origin, axes, (length, 0.6, 0.6), long_axis=0, faces='xXzZy')
    frame.box(wood, origin + axes[1] * 0.45, axes, (length, 0.12, 0.08), long_axis=0, faces='xXYzZy')
    water = origin + axes[1] * 0.52 + axes[0] * 0.08 + axes[2] * 0.08
    frame.quad('puddle', tuple(water), tuple(water + axes[0] * (length - 0.16)),
               tuple(water + axes[0] * (length - 0.16) + axes[2] * 0.44), tuple(water + axes[2] * 0.44), cell=1.0)


def _wheel(frame: Frame, centre: np.ndarray, radius: float, axis: np.ndarray, thickness: float = 0.07) -> None:
    n = 14
    a = cross(axis, UP)
    a /= np.linalg.norm(a)
    b = cross(axis, a)
    ring = [centre + a * radius * math.cos(2 * math.pi * k / n) + b * radius * math.sin(2 * math.pi * k / n)
            for k in range(n)]
    half = axis * thickness / 2
    frame.polygon('oak_dark', [tuple(p + half) for p in ring], u_axis=a, v_up=b)
    frame.polygon('oak_dark', [tuple(p - half) for p in ring[::-1]], u_axis=a, v_up=b)
    for k in range(n):
        k1 = (k + 1) % n
        frame.quad('iron', tuple(ring[k] - half * 1.3), tuple(ring[k1] - half * 1.3), tuple(ring[k1] + half * 1.3),
                   tuple(ring[k] + half * 1.3), cell=2.0)
    frame.box('iron', centre - axis * 0.09 - a * 0.07 - b * 0.07, np.stack([a, b, axis]), (0.14, 0.14, 0.18))


def cart(frame: Frame, x: float, z: float, yaw: float, stream: Stream, *, loaded: str = 'hay') -> None:
    """A two-wheeled farm cart with a plank bed, side boards, shafts and a load."""
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    axes = np.stack([u, UP, n])
    base = np.array([x, 0.0, z])
    frame.box('oak_weathered', base - u * 1.1 - n * 0.7 + UP * 0.75, axes, (2.2, 0.08, 1.4), long_axis=0)
    for side in (-1, 1):
        frame.box('oak_weathered', base - u * 1.1 + n * (0.7 * side - 0.025) + UP * 0.83, axes, (2.2, 0.45, 0.05),
                  long_axis=0)
    for end in (-1, 1):
        frame.box('oak_weathered', base + u * (1.1 * end - 0.025) - n * 0.7 + UP * 0.83, axes, (0.05, 0.45, 1.4),
                  long_axis=1)
    for side in (-1, 1):
        _wheel(frame, base + n * 0.82 * side + UP * 0.62, 0.62, n)
        beam(frame, 'oak_dark', base - u * 1.1 + n * 0.45 * side + UP * 0.72, base + u * 2.6 + n * 0.3 * side + UP * 0.5,
             0.07, 0.09, UP)
    beam(frame, 'oak_dark', base - n * 0.9 + UP * 0.62, base + n * 0.9 + UP * 0.62, 0.09, 0.09, UP)
    if loaded == 'hay':
        for _ in range(7):
            blob(frame, 'hay', tuple(base + u * stream.uniform(-0.8, 0.8) + n * stream.uniform(-0.45, 0.45)
                                     + UP * (1.05 + stream.uniform(0, 0.25))), stream.uniform(0.3, 0.5), squash=0.7)
    elif loaded == 'barrels':
        from openglcontext_towns.props import barrel
        for k in range(3):
            p = base + u * (k - 1) * 0.65
            barrel(frame, (p[0], 0.83, p[2]), 0.3, 0.8)


def haystack(frame: Frame, x: float, z: float, radius: float, height: float, stream: Stream) -> None:
    """A conical rick of hay, built from tapering rings with a pole through the middle."""
    steps = 5
    for k in range(steps):
        r0 = radius * (1.0 - 0.9 * (k / steps) ** 1.4)
        r1 = radius * (1.0 - 0.9 * ((k + 1) / steps) ** 1.4)
        prism(frame, 'hay', (x, height * k / steps, z), r0 * stream.uniform(0.95, 1.05), height / steps, sides=9,
              radius_top=r1, cap=False)
    prism(frame, 'hay', (x, height, z), radius * 0.1, 0.0, sides=9, cap=True)
    beam(frame, 'oak_dark', np.array([x, height - 0.2, z]), np.array([x, height + 0.5, z]), 0.05, 0.05, np.array([1.0, 0, 0]))


def woodpile(frame: Frame, x: float, z: float, width: float, height: float, angle: float, stream: Stream) -> None:
    """Split logs stacked in rows, with a stake at each end."""
    c, s = math.cos(angle), math.sin(angle)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    axes = np.stack([u, UP, n])
    rows = max(2, int(height / 0.14))
    cols = max(3, int(width / 0.14))
    for r in range(rows):
        for k in range(cols):
            if r > 0 and stream.chance(0.04):
                continue
            o = np.array([x, r * 0.14, z]) + u * (k * 0.14 - width / 2 + (0.07 if r % 2 else 0.0)) - n * 0.45
            frame.box('oak_weathered', o, axes, (0.135, 0.135, 0.9 + stream.uniform(-0.05, 0.08)), long_axis=2,
                      faces='zZxXY')
    for end in (-1, 1):
        p = np.array([x, 0.0, z]) + u * (end * (width / 2 + 0.05))
        beam(frame, 'oak_dark', p - n * 0.4, p - n * 0.4 + UP * height * 1.1, 0.09, 0.09, n)
        beam(frame, 'oak_dark', p + n * 0.4, p + n * 0.4 + UP * height * 1.1, 0.09, 0.09, n)


def tree(frame: Frame, x: float, z: float, height: float, stream: Stream, *, kind: str = 'oak') -> None:
    """A broadleaf tree: a tapering trunk with a few boughs, and a crown of leaf clumps."""
    trunk = height * 0.045
    prism(frame, 'oak_weathered', (x, 0.0, z), trunk * 1.5, height * 0.5, sides=7, radius_top=trunk, cap=False)
    crown_y = height * 0.62
    leaves = ('leaf', 'leaf_light', 'leaf_dark')
    count = stream.integer(9, 13)
    for k in range(count):
        a = stream.uniform(0, 2 * math.pi)
        d = stream.uniform(0.0, height * 0.28)
        h = crown_y + stream.uniform(-0.12, 0.3) * height
        blob(frame, stream.choice(leaves), (x + math.cos(a) * d, h, z + math.sin(a) * d),
             height * stream.uniform(0.16, 0.24), squash=0.85)
        if k < 4:
            beam(frame, 'oak_weathered', np.array([x, crown_y - 0.2 * height, z]),
                 np.array([x + math.cos(a) * d * 0.8, h - height * 0.1, z + math.sin(a) * d * 0.8]), trunk * 0.7,
                 trunk * 0.7, UP + np.array([1.0, 0, 0]))
