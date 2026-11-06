"""Street dressing: blobs of foliage, barrels, crates, lanterns, awnings, flower boxes."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from opengl_towns.cloth import awning_sheet, hanging_sheet
from opengl_towns.frame import Frame
from opengl_towns.leafcards import CLUMPS
from opengl_towns.parts import EYE, prism
from opengl_towns.rng import Stream

__all__ = ['blob', 'barrel', 'crate', 'lantern', 'awning', 'flower_box', 'bracket_lantern', 'hanging_pot', 'ivy_patch']


def blob(frame: Frame, material: str, center: Sequence[float], radius: float, *, squash: float = 1.0) -> None:
    """A lump of something: a clump of foliage cards for leaves, ivy and flowers, a rough sphere otherwise.

    Its radius is taken in steps of two centimetres so lumps share a build.
    """
    radius = max(0.02, round(radius / 0.02) * 0.02)
    if material in CLUMPS:
        turn = int(abs(center[0] * 12.9898 + center[2] * 78.233) * 7.0) % 4
        frame.part(('clump', material, round(radius, 3), round(squash, 3), turn),
                   lambda f: _clump(f, material, radius, squash, turn * math.pi / 12.0), center)
        return
    frame.part(('blob', material, round(radius, 3), round(squash, 3)), lambda f: _blob(f, material, (0.0, 0.0, 0.0), radius, squash), center)


def _clump(frame: Frame, name: str, radius: float, squash: float, turn: float) -> None:
    """Foliage cards crossing at the middle: three upright, and one laid flat across the top."""
    material = 'clump_' + name
    half_w, half_h = radius * 1.05, radius * squash * 1.1
    flat = half_w * 0.7
    for k in range(3):
        a = turn + k * math.pi / 3.0
        dx, dz = math.cos(a) * half_w, math.sin(a) * half_w
        frame.quad(material, (-dx, -half_h, -dz), (dx, -half_h, dz), (dx, half_h, dz), (-dx, half_h, -dz), cell=10.0,
                   uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)], shade=(0.0, 1.0, 0.0))
    top = half_h * 0.55
    c, s = math.cos(turn), math.sin(turn)
    corners = [(-flat * c + flat * s, -flat * s - flat * c), (flat * c + flat * s, flat * s - flat * c),
               (flat * c - flat * s, flat * s + flat * c), (-flat * c - flat * s, -flat * s + flat * c)]
    frame.quad(material, *[(x, top, z) for x, z in corners], cell=10.0,
               uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)], shade=(0.0, 1.0, 0.0))


def _blob(frame: Frame, material: str, center: Sequence[float], radius: float, squash: float) -> None:
    cx, cy, cz = center
    rings = [(-0.9, 0.45), (-0.35, 0.92), (0.35, 0.92), (0.9, 0.45)]
    sides = 7
    prev: list[tuple[float, float, float]] | None = None
    for ring_y, ring_r in rings:
        ring = [(cx + radius * ring_r * math.cos(2 * math.pi * k / sides), cy + radius * ring_y * squash,
                 cz + radius * ring_r * math.sin(2 * math.pi * k / sides)) for k in range(sides)]
        if prev is not None:
            for k in range(sides):
                k1 = (k + 1) % sides
                frame.quad(material, prev[k1], prev[k], ring[k], ring[k1], cell=10.0)
        prev = ring
    top = [(cx + radius * 0.45 * math.cos(2 * math.pi * k / sides), cy + radius * 0.9 * squash,
            cz + radius * 0.45 * math.sin(2 * math.pi * k / sides)) for k in range(sides)]
    frame.polygon(material, top[::-1])


def barrel(frame: Frame, center: Sequence[float], radius: float = 0.32, height: float = 0.85, *,
           wood: str = 'oak_mid', iron: str = 'iron') -> None:
    """A banded barrel standing on ``center``."""
    frame.part(('barrel', round(radius, 3), round(height, 3), wood, iron),
               lambda f: _barrel(f, (0.0, 0.0, 0.0), radius, height, wood, iron), center)


def _barrel(frame: Frame, center: Sequence[float], radius: float, height: float, wood: str, iron: str) -> None:
    cx, cy, cz = center
    levels = [(0.0, 0.88), (0.3, 0.98), (0.5, 1.0), (0.7, 0.98), (1.0, 0.88)]
    for (y0, r0), (y1, r1) in zip(levels, levels[1:]):
        prism(frame, wood, (cx, cy + y0 * height, cz), radius * r0, (y1 - y0) * height, sides=10,
              radius_top=radius * r1, cap=False)
    prism(frame, wood, (cx, cy + height, cz), radius * 0.88, 0.0, sides=10, cap=True)
    for frac in (0.12, 0.38, 0.62, 0.88):
        r = radius * (0.88 + 0.12 * math.sin(math.pi * frac)) * 1.03
        prism(frame, iron, (cx, cy + frac * height - 0.02, cz), r, 0.04, sides=10, cap=False)


def crate(frame: Frame, origin: Sequence[float], size: Sequence[float] = (0.6, 0.45, 0.45), *,
          wood: str = 'oak_weathered') -> None:
    frame.box(wood, np.asarray(origin, dtype='f8'), EYE, size, long_axis=0)


def lantern(frame: Frame, position: Sequence[float], *, iron: str = 'iron', glass: str = 'lamp') -> None:
    x, y, z = position
    frame.box(iron, np.array([x - 0.1, y, z - 0.1]), EYE, (0.2, 0.03, 0.2))
    frame.box(glass, np.array([x - 0.08, y + 0.03, z - 0.08]), EYE, (0.16, 0.26, 0.16))
    frame.box(iron, np.array([x - 0.12, y + 0.29, z - 0.12]), EYE, (0.24, 0.04, 0.24))
    frame.box(iron, np.array([x - 0.04, y + 0.33, z - 0.04]), EYE, (0.08, 0.1, 0.08))


def bracket_lantern(frame: Frame, base: Sequence[float], direction: Sequence[float], length: float = 0.8) -> None:
    """A wall bracket with a lantern at its end; ``direction`` is horizontal and outward."""
    bx, by, bz = base
    d = np.asarray(direction, dtype='f8')
    d /= np.linalg.norm(d)
    ex, ez = bx + d[0] * length, bz + d[2] * length
    axes = np.stack([d, np.array([0, 1.0, 0]), np.cross(d, np.array([0, 1.0, 0]))])
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    frame.box('iron', np.array([bx, by, bz]) - axes[2] * 0.015, axes, (length, 0.03, 0.03))
    frame.box('iron', np.array([bx, by - 0.5, bz]) - axes[2] * 0.015 + d * 0.0, axes, (0.03, 0.5, 0.03))
    lantern(frame, (ex, by - 0.34, ez))


def awning(frame: Frame, *, x0: float, x1: float, y: float, z: float, drop: float = 0.45, reach: float = 1.15,
           material: str = 'awning_red') -> None:
    """A sloping cloth awning, from ``y`` on the wall at ``z`` outward and down."""
    # cloth for the engine to drape: tied along the wall, held out at the front corners by the iron rail below
    frame.mesh.cloths.append(awning_sheet(material, frame.point((x0, y, z)), frame.point((x1, y, z)), frame.point((x0, y - drop, z + reach)),
                                          frame.point((x1, y - drop, z + reach)), seed=x0 * 1.3 + z))
    frame.mesh.cloths.append(hanging_sheet(material, frame.point((x0, y - drop, z + reach)), frame.point((x1, y - drop, z + reach)), 0.18,
                                           sag=0.015, seed=x0))
    for x in (x0, x1):
        frame.box('iron', np.array([x - 0.02, y - drop - 0.2, z + reach - 0.03]), EYE, (0.04, 0.2, 0.04))
    frame.box('iron', np.array([x0, y - drop - 0.02, z + reach - 0.03]), EYE, (x1 - x0, 0.04, 0.04))


def flower_box(frame: Frame, *, x0: float, x1: float, y: float, z: float, stream: Stream,
               box: str = 'oak_dark') -> None:
    """A planter along a sill with foliage and a few flowers; ``z`` is the wall face."""
    frame.box(box, np.array([x0, y, z - 0.02]), EYE, (x1 - x0, 0.17, 0.2), long_axis=0)
    count = max(3, int((x1 - x0) / 0.16))
    colours = stream.choice((('flower_red', 'flower_white'), ('flower_yellow', 'flower_red'),
                             ('flower_pink', 'flower_white'), ('flower_white', 'flower_yellow')))
    for k in range(count):
        x = x0 + (x1 - x0) * (k + 0.5) / count
        blob(frame, 'leaf', (x, y + 0.2, z + 0.06 + stream.uniform(-0.03, 0.05)), 0.11 + stream.uniform(0, 0.05),
             squash=0.8)
        if stream.chance(0.8):
            blob(frame, stream.choice(colours), (x + stream.uniform(-0.04, 0.04), y + 0.31,
                                                 z + 0.08 + stream.uniform(0, 0.06)), 0.055)


def hanging_pot(frame: Frame, base: Sequence[float], direction: Sequence[float], stream: Stream) -> None:
    """A planted pot hung from an iron bracket on a wall; ``base`` is on the wall, ``direction`` points out."""
    bx, by, bz = base
    d = np.asarray(direction, dtype='f8')
    d /= np.linalg.norm(d)
    ex, ez = bx + d[0] * 0.5, bz + d[2] * 0.5
    axes = np.stack([d, np.array([0, 1.0, 0]), np.cross(d, np.array([0, 1.0, 0]))])
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    frame.box('iron', np.array([bx, by, bz]) - axes[2] * 0.012, axes, (0.5, 0.025, 0.025))
    frame.box('iron', np.array([bx, by - 0.3, bz]) - axes[2] * 0.012, axes, (0.025, 0.3, 0.025))
    prism(frame, 'clay_pot', (ex, by - 0.34, ez), 0.1, 0.17, sides=8, radius_top=0.13)
    for k in range(5):
        a = stream.uniform(0, 6.28)
        blob(frame, 'leaf' if k % 2 else 'leaf_light', (ex + math.cos(a) * 0.1, by - 0.1 + stream.uniform(0, 0.08),
                                                        ez + math.sin(a) * 0.1), 0.1 + stream.uniform(0, 0.05), squash=0.8)
    if stream.chance(0.7):
        blob(frame, stream.choice(('flower_red', 'flower_yellow', 'flower_pink', 'flower_white')),
             (ex, by - 0.02, ez), 0.065)


def ivy_patch(frame: Frame, origin: Sequence[float] | np.ndarray, right: Sequence[float] | np.ndarray, width: float, height: float,
              normal: Sequence[float] | np.ndarray, stream: Stream, *, density: float = 1.0) -> None:
    """Ivy over a stretch of wall: leaf cards lying against it in overlapping layers, thickest at the foot and thinning upward."""
    o = np.asarray(origin, dtype='f8')
    r = np.asarray(right, dtype='f8')
    n = np.asarray(normal, dtype='f8')
    up = np.array([0.0, 1.0, 0.0])
    count = int(width * height * 5 * density)
    for k in range(count):
        s = stream.uniform(0.0, width)
        # more cards near the bottom: a squared random puts the weight low
        t = height * stream.uniform() ** 1.8
        size = stream.uniform(0.28, 0.5) * (1.1 - 0.5 * t / height)
        material = 'clump_ivy' if stream.chance(0.6) else 'clump_ivy_light'
        a = stream.uniform(-0.5, 0.5)
        u, v = r * math.cos(a) * size / 2, (up * math.cos(a) + r * math.sin(a)) * size / 2
        c = o + r * s + up * t + n * (0.03 + 0.012 * (k % 5))
        frame.quad(material, tuple(c - u - v), tuple(c + u - v), tuple(c + u + v), tuple(c - u + v), cell=10.0,
                   uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)], shade=tuple(n * 0.5 + up * 0.5))
