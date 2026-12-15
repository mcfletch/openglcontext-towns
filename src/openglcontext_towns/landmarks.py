"""Town landmarks: market stalls, the cross, the well."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.cloth import awning_sheet, hanging_sheet
from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import EYE, beam, prism
from openglcontext_towns.props import barrel, blob, crate
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['warding_line', 'market_stall', 'market_cross', 'market_square', 'stall_layout', 'Stall']

UP = np.array([0.0, 1.0, 0.0])


def _timber(frame: Frame, a: np.ndarray, b: np.ndarray, size: float, material: str = 'oak_mid') -> None:
    """A squared timber from ``a`` to ``b``."""
    direction = b - a
    if float(np.linalg.norm(direction)) < 1e-4:
        return
    side = cross(direction, UP)
    if float(np.linalg.norm(side)) < 1e-6:
        side = np.array([1.0, 0.0, 0.0])
    beam(frame, material, a, b, size, size, side)


def market_stall(frame: Frame, x: float, y: float, z: float, yaw: float, stream: Stream, *, width: float = 3.0,
                 depth: float = 1.9, left_post: bool = True) -> None:
    """A timber market stall: posts, rails, a cloth roof, a plank counter on trestles and goods heaped on it.

    The stall's front faces +z in its own frame (turned by ``yaw``); ``left_post`` is false where the stall
    beside it already stands a post on that line. Stalls are built from a few patterns: one of four goods and awning
    colours for each width, and ``stream`` says which.
    """
    variant = stream.child('variant').integer(0, 3)
    width = round(width, 1)
    frame.part(('stall', width, round(depth, 1), left_post, variant, frame.detail),
               lambda f: _market_stall(f, Stream(5, 'stall', width, round(depth, 1), left_post, variant), width, depth, left_post),
               (x, y, z), yaw)


def _market_stall(frame: Frame, stream: Stream, width: float, depth: float, left_post: bool) -> None:
    x = y = z = yaw = 0.0
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    base = np.array([x, y, z])
    axes = np.stack([u, UP, n])

    def P(a: float, h: float, d: float) -> np.ndarray:
        return base + u * a + UP * h + n * d

    front, back = depth / 2, -depth / 2
    hf, hb = 2.05, 2.5
    # the frame: a post at each corner, rails along the front and back at the top, ties from front to back
    for a in ((-width / 2,) if left_post else ()) + (width / 2,):
        _timber(frame, P(a, 0.0, front), P(a, hf, front), 0.11)
        _timber(frame, P(a, 0.0, back), P(a, hb, back), 0.11)
        _timber(frame, P(a, hf, front), P(a, hb, back), 0.08)
        # a diagonal brace pegged into each post
        _timber(frame, P(a, 1.55, front), P(a, hf, front - 0.0) + u * (0.35 if a < 0 else -0.35), 0.06)
    _timber(frame, P(-width / 2, hf, front), P(width / 2, hf, front), 0.1)
    _timber(frame, P(-width / 2, hb, back), P(width / 2, hb, back), 0.1)
    # the roof: cloth tied over the ties, hanging a little below the front rail as a valance
    awning = stream.child('cloth').choice(('awning_red', 'awning_blue', 'awning_green', 'awning_ochre'))
    # the engine drapes it: a sheet tied along the back rail and to the front posts, sagging between them, and a valance below
    frame.mesh.cloths.append(awning_sheet(awning, P(-width / 2 - 0.05, hb + 0.04, back - 0.05), P(width / 2 + 0.05, hb + 0.04, back - 0.05),
                                          P(-width / 2 - 0.05, hf + 0.04, front + 0.2), P(width / 2 + 0.05, hf + 0.04, front + 0.2),
                                          seed=x * 0.7 + z))
    frame.mesh.cloths.append(hanging_sheet(awning, P(-width / 2 - 0.05, hf + 0.04, front + 0.2), P(width / 2 + 0.05, hf + 0.04, front + 0.2),
                                           0.3, sag=0.025, seed=z))
    # the counter: a plank on two trestles with a lower shelf
    counter_h, counter_d = 0.9, 0.7
    frame.box('oak_mid', P(-width / 2 + 0.1, counter_h, front - 0.1) - n * counter_d, axes, (width - 0.2, 0.07, counter_d), long_axis=0)
    frame.box('oak_dark', P(-width / 2 + 0.1, counter_h + 0.07, front - 0.1) - n * 0.04, axes, (width - 0.2, 0.1, 0.04), long_axis=0)
    for a in (-width / 2 + 0.35, width / 2 - 0.35):
        for d in (front - 0.2, front - 0.1 - counter_d + 0.1):
            _timber(frame, P(a - 0.25, 0.0, d), P(a, counter_h, d), 0.08, 'oak_dark')
            _timber(frame, P(a + 0.25, 0.0, d), P(a, counter_h, d), 0.08, 'oak_dark')
        _timber(frame, P(a, 0.3, front - 0.2), P(a, 0.3, front - 0.1 - counter_d + 0.1), 0.07, 'oak_dark')
    frame.box('oak_weathered', P(-width / 2 + 0.3, 0.3, front - 0.1) - n * counter_d, axes, (width - 0.6, 0.05, counter_d - 0.1), long_axis=0)
    goods = stream.child('goods').choice(('fruit', 'cloth', 'pots', 'bread', 'fish', 'cheese', 'vegetables', 'wool'))
    slots = max(3, int((width - 0.4) / 0.42)) if frame.detail == 0 else 0
    for k in range(slots):
        a = -width / 2 + 0.3 + k * (width - 0.6) / (slots - 1)
        p = P(a, counter_h + 0.07, front - 0.45)
        sk = stream.child('g', k)
        if goods == 'fruit':
            for j in range(3):
                blob(frame, sk.child(j).choice(('flower_red', 'flower_yellow', 'leaf_light')), tuple(p + u * sk.child('x', j).uniform(-0.1, 0.1) + n * sk.child('z', j).uniform(-0.18, 0.18) + UP * (0.08 + 0.1 * j)), 0.09)
        elif goods == 'vegetables':
            blob(frame, sk.choice(('leaf', 'leaf_light', 'ivy_light', 'sack')), tuple(p + UP * 0.12), 0.17, squash=0.8)
        elif goods == 'pots':
            prism(frame, 'clay_pot', tuple(p), 0.1, 0.22 + 0.06 * (k % 3), sides=8, radius_top=0.12)
        elif goods in ('bread', 'cheese'):
            blob(frame, 'sack' if goods == 'bread' else 'hay', tuple(p + UP * 0.07), 0.13, squash=0.55)
        elif goods == 'fish':
            frame.box('oak_weathered', p - u * 0.15 - n * 0.2, axes, (0.3, 0.1, 0.4))
            blob(frame, 'trim_white', tuple(p + UP * 0.14), 0.08, squash=0.4)
        else:
            frame.box(sk.choice(('awning_red', 'awning_blue', 'curtain', 'sack')), p - u * 0.18 - n * 0.22, axes, (0.36, 0.1 + 0.07 * (k % 3), 0.44))
    # produce and goods hung from the front rail, and baskets and sacks on the ground
    for k in range(max(2, int(width / 0.7)) if frame.detail == 0 else 0):
        a = -width / 2 + 0.4 + k * 0.7
        drop = stream.child('hang', k).uniform(0.2, 0.55)
        beam(frame, 'iron', P(a, hf - 0.02, front - 0.05), P(a, hf - drop, front - 0.05), 0.012, 0.012, n)
        blob(frame, stream.child('h', k).choice(('flower_red', 'leaf_light', 'sack', 'hay')), tuple(P(a, hf - drop - 0.05, front - 0.05)), 0.055, squash=1.4)
    for k in range(2 if frame.detail == 0 else 0):
        a = width / 2 - 0.4 - k * 0.8 + stream.child('bk', k).uniform(-0.2, 0.2)
        if stream.child('bk2', k).chance(0.7):
            prism(frame, 'oak_weathered', tuple(P(a, 0.0, front + 0.35)), 0.28, 0.4, sides=8, radius_top=0.33)
            blob(frame, 'hay', tuple(P(a, 0.4, front + 0.35)), 0.26, squash=0.5)
        else:
            blob(frame, 'sack', tuple(P(a, 0.25, front + 0.35)), 0.3, squash=0.9)
    if stream.child('barrel').chance(0.4):
        barrel(frame, tuple(P(-width / 2 + 0.4, 0.0, back + 0.4)), 0.3, 0.8)


def market_cross(frame: Frame, x: float, y: float, z: float) -> None:
    """A stepped market cross: three octagonal steps, a shaft, and a small carved head."""
    for k, r in enumerate((2.0, 1.55, 1.1)):
        prism(frame, 'stone_blocks', (x, y + 0.22 * k, z), r, 0.22, sides=8)
    prism(frame, 'stone_blocks', (x, y + 0.66, z), 0.32, 2.6, sides=8, radius_top=0.22)
    frame.box('stone_blocks', np.array([x - 0.42, y + 3.2, z - 0.42]), EYE, (0.84, 0.84, 0.84))
    frame.box('stone_blocks', np.array([x - 0.1, y + 4.0, z - 0.1]), EYE, (0.2, 0.7, 0.2))
    frame.box('stone_blocks', np.array([x - 0.35, y + 4.35, z - 0.1]), EYE, (0.7, 0.18, 0.2))


@dataclass(frozen=True)
class Stall:
    """One stall of a market square: where it stands relative to the square's centre, which way it faces, and what is left in front of it."""

    x: float
    z: float
    yaw: float
    width: float
    #: The stall's row (its z in the square's own frame), before any shift.
    row_z: float
    #: How far the stall was moved along its row and across it from its place in the row.
    offset: tuple[float, float]
    left_post: bool
    #: The pair of row and side, and the number along the row: the stall's identity, for its own stream.
    key: tuple[int, int, int]
    #: Things left in the aisle in front of it: ``(kind, x, z)`` relative to the square's centre, kind ``crate`` or ``barrel``.
    clutter: tuple[tuple[str, float, float], ...] = ()


def stall_layout(size: tuple[float, float], angle: float, stream: Stream, *, jumble: float = 0.0) -> list[Stall]:
    """The stalls of a market square ``size`` metres across, turned ``angle``, in back-to-back rows with narrow aisles.

    At ``jumble`` 0 the rows are straight and every stall faces its aisle. As it rises to 1 each stall is turned up to 0.35 radians and
    moved up to 0.45 m along its row and 0.3 m across it, the widths vary more, more stalls are missing, and crates and barrels are left in
    the aisles in front of them. The layout is the same for the same stream.
    """
    jumble = min(max(jumble, 0.0), 1.0)
    c, s = math.cos(angle), math.sin(angle)
    margin = 3.0
    row_depth = 1.9
    aisle = 2.3
    pitch = 2 * row_depth + aisle
    rows = max(1, int((size[1] - 2 * margin + aisle) / pitch))
    z0 = -((rows * pitch - aisle) / 2)
    gap_chance = 0.07 + 0.25 * jumble
    stalls: list[Stall] = []
    for r in range(rows):
        for side in (0, 1):
            # the two rows of a pair stand back to back, their fronts to the aisles either side
            zc = z0 + r * pitch + (row_depth / 2 if side == 0 else row_depth * 1.5)
            facing = angle if side == 0 else angle + math.pi
            a = -size[0] / 2 + margin
            end = size[0] / 2 - margin
            k = 0
            while a < end - 1.6:
                spread = 0.6 + 0.3 * jumble
                w = round(stream.child('w', r, side, k).uniform(2.4 - spread * 0.5 * jumble, 3.5 + spread * jumble) / 0.3) * 0.3
                if a + w > end:
                    break
                px = a + w / 2
                if math.hypot(px, zc) < 6.0 or stream.child('gap', r, side, k).chance(gap_chance):
                    a += w
                    k += 1
                    continue
                jitter = stream.child('jitter', r, side, k)
                along, across = jitter.uniform(-0.45, 0.45) * jumble, jitter.uniform(-0.3, 0.3) * jumble
                turn = jitter.uniform(-0.35, 0.35) * jumble
                lx, lz = px + along, zc + across
                clutter = []
                if jumble > 0.0 and jitter.chance(0.55 * jumble):
                    toward = 1.0 if side == 0 else -1.0
                    kx, kz = lx + jitter.uniform(-w / 2, w / 2), zc + toward * (row_depth / 2 + 0.55 + 0.4 * jitter.uniform())
                    clutter.append((jitter.choice(('crate', 'barrel')), kx * c - kz * s, kx * s + kz * c))
                stalls.append(Stall(lx * c - lz * s, lx * s + lz * c, facing + turn, w, zc, (along, across),
                                    k == 0 or stream.child('gap', r, side, k - 1).chance(gap_chance), (r, side, k), tuple(clutter)))
                a += w
                k += 1
    return stalls


def market_square(frame: Frame, centre: tuple[float, float], size: tuple[float, float], angle: float, height: Callable[[float, float], float],
                  stream: Stream, *, jumble: float = 0.0) -> None:
    """A square with a cross at its middle and stalls packed in back-to-back rows with narrow aisles, straight at ``jumble`` 0 and
    jumbled toward 1 (:func:`stall_layout`)."""
    cx, cz = centre
    market_cross(frame, cx, float(height(cx, cz)), cz)
    row_depth = 1.9
    for stall in stall_layout(size, angle, stream, jumble=jumble):
        wx, wz = cx + stall.x, cz + stall.z
        market_stall(frame, wx, float(height(wx, wz)), wz, stall.yaw, stream.child('s', *stall.key), width=stall.width, depth=row_depth,
                     left_post=stall.left_post)
        for kind, kx, kz in stall.clutter:
            px, pz = cx + kx, cz + kz
            if kind == 'barrel':
                barrel(frame, (px, float(height(px, pz)), pz), 0.3, 0.8)
            else:
                crate(frame, (px, float(height(px, pz)), pz), (0.6, 0.5, 0.5))


def warding_line(frame: Frame, a: np.ndarray, b: np.ndarray, stream: Stream, *, sag: float = 0.7, wards: int = 9) -> None:
    """A rope hung in a curve between two points (x, y, z) with what a frightened street ties to it: iron bells, bundles of herbs and garlic, bone wards and rags."""
    a, b = np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')
    span = b - a
    length = float(np.linalg.norm(span))
    if length < 1.0:
        return
    side = cross(span / length, UP)
    side = side / max(float(np.linalg.norm(side)), 1e-9)
    fine = max(wards * 2, 8)
    points = [a + span * t - UP * sag * 4.0 * t * (1.0 - t) for t in np.linspace(0.0, 1.0, fine + 1)]
    for p, q in zip(points, points[1:], strict=False):
        beam(frame, 'rope', p, q, 0.014, 0.014, side)
    for k in range(wards):
        at = points[1 + (k * (fine - 2)) // max(wards - 1, 1)]
        kind = stream.child('w', k).choice(('bell', 'herbs', 'garlic', 'bone', 'rag'))
        beam(frame, 'rope', at, at - UP * 0.12, 0.006, 0.006, side)
        hang = at - UP * 0.12
        if kind == 'bell':
            prism(frame, 'iron', tuple(hang - UP * 0.1), 0.06, 0.1, sides=6, radius_top=0.02)
        elif kind == 'herbs':
            prism(frame, 'leaf_dark', tuple(hang - UP * 0.3), 0.075, 0.3, sides=6, radius_top=0.02)
        elif kind == 'garlic':
            for j in range(4):
                prism(frame, 'trim_white', tuple(hang - UP * (0.06 + 0.07 * j)), 0.035, 0.06, sides=5)
        elif kind == 'bone':
            prism(frame, 'bone_weathered', tuple(hang - UP * 0.2), 0.016, 0.2, sides=4)
        else:
            prism(frame, 'cloth_russet', tuple(hang - UP * 0.35), 0.05, 0.35, sides=4, radius_top=0.02)


def bunting(frame: Frame, a: np.ndarray, b: np.ndarray, stream: Stream, *, sag: float = 0.7, flags: int = 18) -> None:
    """A line of small triangular flags hung in a curve between two points (x, y, z)."""
    a, b = np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')
    span = b - a
    length = float(np.linalg.norm(span))
    if length < 1.0:
        return
    along = span / length
    side = cross(along, UP)
    side = side / max(float(np.linalg.norm(side)), 1e-9)
    colours = ('flower_red', 'flower_yellow', 'awning_blue', 'awning_green', 'trim_white', 'flower_pink')
    points = [a + span * t - UP * sag * 4.0 * t * (1.0 - t) for t in np.linspace(0.0, 1.0, flags + 1)]
    for k in range(flags):
        p, q = points[k], points[k + 1]
        beam(frame, 'iron', p, q, 0.012, 0.012, side)
        mid = (p + q) / 2
        w = float(np.linalg.norm(q - p)) * 0.8
        left, right = mid - along * w / 2, mid + along * w / 2
        tip = mid - UP * w * 1.1
        material = stream.child('f', k).choice(colours)
        frame.polygon(material, [tuple(right), tuple(left), tuple(tip)], u_axis=along)
        frame.polygon(material, [tuple(left), tuple(right), tuple(tip)], u_axis=along)
