"""The smithy's fire: the forge hearth under its hood and the double bellows that blows it."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import (
    Point,
    Pose,
    bar,
    box,
    face,
    furnishing,
    massing,
    nail,
    unit,
)
from openglcontext_towns.heroes.trades.shapes import blob, tube
from openglcontext_towns.heroes.trades.smithy_tools import WORLD, rod
from openglcontext_towns.rng import Stream

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ('smithy_forge', 'smithy_bellows')


def _count(f: Frame, fine: int, coarse: int, far: int) -> int:
    return fine if f.detail == 0 else coarse if f.detail == 1 else far


def _plane(f: Frame, material: str, points: Sequence[Point], want: Point) -> None:
    """A planar face of ``points`` facing along ``want``, its picture running along the first edge and up the last."""
    p = [np.asarray(q, dtype='f8') for q in points]
    face(f, material, p, np.asarray(want, dtype='f8'), u_axis=unit(p[1] - p[0]), v_up=unit(p[-1] - p[0]))


# --- the forge ------------------------------------------------------------------------------------------------------

HALF = 0.76          # half the width of the forge
DECK = 0.9           # the top of the hearth
LINTEL = (1.74, 1.96)
BACK, FRONT = -0.5, 0.16  # the wall behind and the front of the hood


def _hearth_body(f: Frame) -> None:
    """The raised hearth: a stone plinth, brick walls and a coping of stone slabs round the fire pit."""
    box(f, 'stone_grey', (-HALF - 0.02, 0.0, BACK), (HALF + 0.02, 0.1, 0.52), bevel=0.012, grain=0)
    box(f, 'brick_chimney', (-HALF, 0.1, BACK), (HALF, 0.84, 0.5), grain=0)
    # the coping: a front slab, a back strip and a slab each side of the pit
    box(f, 'stone_grey', (-HALF - 0.02, 0.84, 0.05), (HALF + 0.02, DECK, 0.54), bevel=0.012, grain=0)
    box(f, 'stone_grey', (-HALF, 0.84, BACK), (HALF, DECK, -0.42), bevel=0.012, grain=0)
    for sign in (-1.0, 1.0):
        lo, hi = sorted((sign * 0.34, sign * (HALF + 0.02)))
        box(f, 'stone_grey', (lo, 0.84, -0.42), (hi, DECK, 0.05), bevel=0.012, grain=0)


def _pit(f: Frame) -> None:
    """The fire pit sunk into the deck: a sooted brick lining, a floor of ash and the tuyere set in the fireback."""
    for x0, x1, z0, z1 in ((-0.34, -0.3, -0.42, 0.05), (0.3, 0.34, -0.42, 0.05), (-0.3, 0.3, 0.01, 0.05), (-0.3, 0.3, -0.42, -0.38)):
        box(f, 'brick_sooted', (x0, 0.8, z0), (x1, DECK, z1), grain=0)
    f.quad('soot', (-0.3, 0.8, 0.01), (0.3, 0.8, 0.01), (0.3, 0.8, -0.38), (-0.3, 0.8, -0.38))
    if f.detail >= 2:
        return
    # the fireback and the tuyere that comes through it
    box(f, 'iron_forged', (-0.3, DECK, -0.497), (0.3, 1.38, -0.475), bevel=0.01, grain=0)
    for x in (-0.25, 0.25):
        for y in (1.1, 1.3):
            nail(f, (x, y, -0.473), size=0.022)
    steps = _count(f, 8, 5, 3)
    tube(f, 'iron_forged', [(0.0, 0.985, -0.475), (0.0, 0.975, -0.42), (0.0, 0.955, -0.36)], [0.04, 0.03, 0.017], steps)
    tube(f, 'iron_forged', [(0.0, 0.985, -0.48), (-0.2, 0.985, -0.47), (-0.46, 0.98, -0.45), (-0.76, 0.98, -0.44)], 0.026, steps, caps=False)
    for x in (-0.2, -0.46):
        tube(f, 'iron_forged', [(x, 0.985, -0.46), (x, 0.985, -0.45)], 0.034, steps, caps=True)


def _fire(f: Frame) -> None:
    """A heap of coal with embers glowing at the tuyere and a billet heating in it."""
    stream = Stream('smithy_forge')
    blob(f, 'coal', (0.0, 0.8, -0.19), (0.27, 0.085, 0.19), columns=_count(f, 14, 8, 6), rows=_count(f, 6, 4, 3), flat=0.35, base=0.8, stream=stream.child('mound'), lump=0.1)
    if f.detail >= 2:
        return
    lumps = [(-0.16, -0.12, 0.034), (0.12, -0.08, 0.04), (0.05, -0.26, 0.036), (-0.1, -0.28, 0.03), (0.19, -0.22, 0.03), (-0.2, -0.2, 0.028), (0.0, -0.05, 0.03)]
    for k, (x, z, r) in enumerate(lumps[:_count(f, 7, 4, 0)]):
        blob(f, 'coal', (x, 0.87 + 0.01 * (k % 3), z), (r * 1.2, r * 0.8, r), columns=_count(f, 8, 6, 4), rows=_count(f, 5, 3, 2), stream=stream.child(k), lump=0.2, turn=k)
    for k, (x, z, r) in enumerate(((0.0, -0.25, 0.075), (-0.07, -0.19, 0.05), (0.07, -0.18, 0.055))[:_count(f, 3, 2, 0)]):
        blob(f, 'embers', (x, 0.905, z), (r, r * 0.55, r * 0.85), columns=_count(f, 9, 6, 4), rows=_count(f, 5, 3, 2), stream=stream.child('ember', k), lump=0.12)
    # a billet of iron lying in the fire, white at the tip and cherry back along it
    bar(f, 'iron_hot', (0.0, 0.91, -0.22), (-0.02, 0.912, -0.12), 0.034, 0.03, bevel=0.003)
    bar(f, 'iron_cherry', (-0.02, 0.912, -0.12), (-0.1, 0.92, 0.3), 0.032, 0.028, bevel=0.003)
    bar(f, 'iron_forged', (-0.1, 0.92, 0.3), (-0.135, 0.925, 0.52), 0.03, 0.026, bevel=0.003)


def _hood(f: Frame) -> None:
    """Two brick cheeks carry an oak lintel; above it the hood narrows to the chimney breast, faced with brick outside and soot inside."""
    top_y, breast_y, ceiling = LINTEL[1], 2.4, 2.6
    for sign in (-1.0, 1.0):
        lo, hi = sorted((sign * 0.61, sign * HALF))
        box(f, 'brick_chimney', (lo, DECK, BACK), (hi, top_y, FRONT), grain=0)
    box(f, 'oak_dark', (-HALF - 0.02, LINTEL[0], -0.04), (HALF + 0.02, top_y, FRONT + 0.02), bevel=0.012, grain=0)
    if f.detail == 0:
        for x in (-0.55, -0.18, 0.18, 0.55):
            nail(f, (x, 1.85, FRONT + 0.022), size=0.02)
    bx = 0.38  # the breast's half width
    # the outer faces: a slope each side and in front, then the straight breast
    s_front = [(-HALF, top_y, FRONT), (HALF, top_y, FRONT), (bx, breast_y, -0.14), (-bx, breast_y, -0.14)]
    _plane(f, 'brick_chimney', s_front, (0.0, 0.6, 1.0))
    for sign in (-1.0, 1.0):
        _plane(f, 'brick_chimney', [(sign * HALF, top_y, BACK), (sign * HALF, top_y, FRONT), (sign * bx, breast_y, -0.14), (sign * bx, breast_y, BACK)], (sign * 1.0, 0.7, 0.0))
        _plane(f, 'brick_chimney', [(sign * bx, breast_y, BACK), (sign * bx, breast_y, -0.14), (sign * bx, ceiling, -0.14), (sign * bx, ceiling, BACK)], (sign, 0.0, 0.0))
    _plane(f, 'brick_chimney', [(-bx, breast_y, -0.14), (bx, breast_y, -0.14), (bx, ceiling, -0.14), (-bx, ceiling, -0.14)], (0.0, 0.0, 1.0))
    box(f, 'stone_grey', (-bx - 0.05, ceiling - 0.09, BACK), (bx + 0.05, ceiling, -0.09), bevel=0.01, grain=0)
    # inside: the back wall, the cheeks' faces and the hood's underside, black with soot
    ix = 0.27
    back = [(-0.61, DECK), (0.61, DECK), (0.61, LINTEL[0]), (ix, breast_y), (ix, ceiling), (-ix, ceiling), (-ix, breast_y), (-0.61, LINTEL[0])]
    f.polygon('brick_sooted', [(x, y, BACK + 0.002) for x, y in back], u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 1.0, 0.0))
    for sign in (-1.0, 1.0):
        _plane(f, 'brick_sooted', [(sign * 0.61, DECK, BACK), (sign * 0.61, DECK, 0.06), (sign * 0.61, LINTEL[0], 0.06), (sign * 0.61, LINTEL[0], BACK)], (-sign, 0.0, 0.0))
        _plane(f, 'brick_sooted', [(sign * 0.61, LINTEL[0], BACK), (sign * 0.61, LINTEL[0], 0.06), (sign * ix, breast_y, -0.2), (sign * ix, breast_y, BACK)], (-sign, -0.6, 0.0))
        _plane(f, 'brick_sooted', [(sign * ix, breast_y, BACK), (sign * ix, breast_y, -0.2), (sign * ix, ceiling, -0.2), (sign * ix, ceiling, BACK)], (-sign, 0.0, 0.0))
    _plane(f, 'brick_sooted', [(-0.61, LINTEL[0], 0.06), (0.61, LINTEL[0], 0.06), (ix, breast_y, -0.2), (-ix, breast_y, -0.2)], (0.0, -0.6, -1.0))
    _plane(f, 'brick_sooted', [(-ix, breast_y, -0.2), (ix, breast_y, -0.2), (ix, ceiling, -0.2), (-ix, ceiling, -0.2)], (0.0, 0.0, -1.0))


@furnishing('smithy_forge', (1.56, 2.6, 1.046), 'a brick forge: a hearth 0.9 high with a coal fire, an iron tuyere through the fireback, an oak lintel, a hood and a chimney '
            'breast to the 2.6 ceiling; its back stands on the wall and the work area is toward +z')
def smithy_forge(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('brick_chimney', (-HALF, 0.0, BACK), (HALF, DECK, 0.52)), ('brick_chimney', (-HALF, DECK, BACK), (-0.61, 1.96, FRONT)),
                ('brick_chimney', (0.61, DECK, BACK), (HALF, 1.96, FRONT)), ('oak_dark', (-HALF, LINTEL[0], -0.04), (HALF, 1.96, FRONT)),
                ('brick_chimney', (-0.62, 1.96, BACK), (0.62, 2.18, 0.0)), ('brick_chimney', (-0.5, 2.18, BACK), (0.5, 2.4, -0.1)),
                ('brick_chimney', (-0.38, 2.4, BACK), (0.38, 2.6, -0.14)))
        return
    _hearth_body(f)
    _pit(f)
    _fire(f)
    _hood(f)


# --- the bellows ----------------------------------------------------------------------------------------------------

def _outline(length: float, nose: float, widest: float, count: int) -> list[tuple[float, float]]:
    """The plan of a bellows board in local x and y, y from 0 at the nose to ``-length`` at the round back, convex and symmetrical about x = 0."""
    round_from = 0.66 * length
    half = []
    for k in range(count + 1):
        t = k / count * length
        if t <= round_from:
            w = nose + (widest - nose) * math.sin(0.5 * math.pi * min(1.0, t / (round_from * 0.95))) ** 1.15
        else:
            w = widest * math.sqrt(max(0.0, 1.0 - ((t - round_from) / (length - round_from)) ** 2))
        half.append((w, -t))
    right = half[:-1]
    left = [(-w, y) for w, y in half[::-1]]
    return [*right, *left]


class _Board:
    """A bellows board: a plan outline in a pose that carries the hinge at its nose, drawn as a timber slab."""

    def __init__(self, pose: Pose, outline: list[tuple[float, float]], thickness: float) -> None:
        self.pose = pose
        self.outline = outline
        self.thickness = thickness

    def ring(self, z: float) -> list[np.ndarray]:
        """The outline lifted to local height ``z``, in model coordinates."""
        return [self.pose.point((x, y, z)) for x, y in self.outline]

    def draw(self, f: Frame, material: str, rim: str) -> None:
        t = self.thickness / 2
        # the faces of the slab: a polygon above and below, and the edge as strips
        face(f, material, self.ring(t), self.pose.direction((0.0, 0.0, 1.0)))
        face(f, material, self.ring(-t), self.pose.direction((0.0, 0.0, -1.0)))
        top, bottom = self.ring(t), self.ring(-t)
        centre = np.mean(top, axis=0)
        for i in range(len(top)):
            j = (i + 1) % len(top)
            quad = [bottom[i], bottom[j], top[j], top[i]]
            face(f, rim, quad, np.mean(quad, axis=0) - centre)


def _leather(f: Frame, lower: list[np.ndarray], upper: list[np.ndarray], bulge: float) -> None:
    """The folded leather between two boards' outlines: a fold bulging outward at the middle and a wooden hoop through the fold."""
    n = len(lower)
    centre = np.mean([*lower, *upper], axis=0)
    mids = []
    for a, b in zip(lower, upper, strict=True):
        m = (a + b) / 2
        out = m - centre
        out[1] = 0.0
        mids.append(m + unit(out) * bulge * min(1.0, float(np.linalg.norm(a - b)) / 0.12))
    for i in range(n):
        j = (i + 1) % n
        if float(np.linalg.norm(lower[i] - upper[i])) < 0.012 and float(np.linalg.norm(lower[j] - upper[j])) < 0.012:
            continue
        for near, far in ((lower, mids), (mids, upper)):
            quad = [near[i], near[j], far[j], far[i]]
            face(f, 'leather', quad, np.mean(quad, axis=0) - centre, u_axis=unit(quad[1] - quad[0]), v_up=unit(quad[3] - quad[0]))
    if f.detail == 0:
        tube(f, 'oak_dark', mids, 0.008, 4, closed=True)


@furnishing('smithy_bellows', (0.72, 1.69, 2.0), 'a smith\'s double bellows of oak boards and leather on a timber frame with a pole lever; the iron nozzle points toward -z, to be turned '
            'toward the forge, and the handle end of the lever is at +z')
def smithy_bellows(f: Frame) -> None:
    hinge_y, hinge_z = 1.0, -0.1
    length = 0.9
    outline = _outline(length, 0.05, 0.255, 11 if f.detail == 0 else 6)
    # a board's local x is across, local y runs toward the nose (-z) and local z is up
    to_world = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

    def pose_at(angle: float) -> Pose:
        tilt = Pose.about((1.0, 0.0, 0.0), angle, (0.0, 0.0, 0.0))
        return Pose((0.0, hinge_y, hinge_z), tilt.rotation @ to_world)

    middle = _Board(pose_at(0.0), outline, 0.03)
    lower = _Board(pose_at(math.radians(15)), outline, 0.024)
    upper = _Board(pose_at(math.radians(-8)), outline, 0.024)
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.27, 0.78, -0.2), (0.27, 1.2, 0.8)), ('iron_forged', (-0.04, 0.9, -0.85), (0.04, 1.06, -0.2)),
                ('oak_dark', (-0.36, 0.0, -0.22), (-0.28, 1.5, 0.72)), ('oak_dark', (0.28, 0.0, -0.22), (0.36, 1.5, 0.72)),
                ('oak_dark', (-0.04, 1.2, 0.0), (0.04, 1.6, 1.07)))
        return
    for board in (middle, lower, upper):
        board.draw(f, 'oak_dark', 'oak_mid')
    _leather(f, middle.ring(-0.015), lower.ring(0.012), 0.065)
    _leather(f, upper.ring(-0.012), middle.ring(0.015), 0.055)
    # the nose block the boards are hinged on, and the nozzle through it
    box(f, 'oak_dark', (-0.075, 0.84, -0.26), (0.075, 1.17, -0.07), bevel=0.01, grain=0)
    rod(f, WORLD, 'iron_forged', [(0.0, 1.0, -0.2), (0.0, 0.995, -0.45), (0.0, 0.985, -0.7), (0.0, 0.975, -0.9)], [0.045, 0.03, 0.019, 0.011], _count(f, 10, 6, 4), smooth=3)
    tube(f, 'iron_forged', [(0.0, 1.0, -0.43), (0.0, 0.995, -0.45)], 0.036, _count(f, 10, 6, 4), caps=True)
    _frame(f)


def _frame(f: Frame) -> None:
    """The frame: two sills, four posts, side rails the middle board rests between, cross beams and the lever pole with its rods."""
    for sign in (-1.0, 1.0):
        x = sign * 0.31
        box(f, 'oak_dark', (x - 0.05, 0.0, -0.3), (x + 0.05, 0.1, 0.8), bevel=0.01, grain=2)
        for z in (-0.2, 0.6):
            box(f, 'oak_dark', (x - 0.045, 0.1, z - 0.045), (x + 0.045, 1.52, z + 0.045), bevel=0.008, grain=1)
        box(f, 'oak_dark', (x - 0.03, 0.95, -0.22), (x + 0.03, 1.02, 0.62), bevel=0.006, grain=2)
    for z in (-0.2, 0.6):
        box(f, 'oak_dark', (-0.36, 1.46, z - 0.05), (0.36, 1.56, z + 0.05), bevel=0.008, grain=0)
    # the lever: an oak pole pivoted on the rear beam, a handle toward +z, rods down to the lower board
    pole = [(0.0, 1.66, 0.28), (0.0, 1.6, 0.45), (0.0, 1.55, 0.6), (0.0, 1.3, 0.9), (0.0, 1.14, 1.08)]
    rod(f, WORLD, 'oak_mid', pole, [0.03, 0.032, 0.033, 0.028, 0.022], 8 if f.detail == 0 else 5, smooth=3)
    box(f, 'iron_forged', (-0.045, 1.5, 0.55), (0.045, 1.6, 0.65), bevel=0.004, grain=0)
    bar(f, 'iron_forged', (-0.31, 1.64, 0.28), (0.31, 1.64, 0.28), 0.02, 0.02)
    for x in (-0.31, 0.31):
        tube(f, 'iron_forged', [(x, 1.64, 0.28), (x, 1.2, 0.28), (x, 0.9, 0.28)], 0.008, 5 if f.detail == 0 else 4)
