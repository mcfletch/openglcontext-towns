"""The curtain wall of the Wyvern's Nest's court: fieldstone bays, ashlar piers and the shapes they are laid from.

A bay is 4 m long along its own x, 0.8 m thick, 2.8 m high to the top of its coping, with its outside toward +z and its centre
on the ground at the origin. It is a rubble core faced on both sides with courses of single stones stamped from one template
(:func:`block_solid`), capped by overlapping slabs of coping, and shaded green and dark toward the ground where the splash and
the damp are. Five variants differ in what has grown or fallen on them: plain, ivy on the outside, moss and a spill of fallen
stone, and a length mended in squared blocks. A pier is 1.3 m square and 3.3 m high with long and short quoins at its corners, a moulded foot
and a stepped pyramid cap. Detail 1 is the core, the coping and the foot as boxes with the rubble texture; detail 2 is one box.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from functools import cache, partial

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.court import HEIGHT, PIER
from opengl_towns.heroes.furnishings_base import obox
from opengl_towns.heroes.grounds import SEED, Solid, Stamps, _solid, noise, tone
from opengl_towns.parts import EYE
from opengl_towns.rng import Stream

__all__ = ['block_solid', 'build_bay', 'build_collider', 'build_pier', 'BAY_VARIANTS', 'CORE', 'COPING', 'PIER_HEIGHT']

#: Half the thickness of the rubble core: the facing stones stand a little proud of it, and the coping overhangs it.
CORE = 0.34
#: The height of the coping's underside, and of a pier's shaft.
COPING = HEIGHT - 0.16
PIER_HEIGHT = 3.3

FACING = ('stone_warm', 'stone_grey', 'stone_blocks', 'stone_rubble', 'stone_granite')
FACING_WEIGHTS = (3.0, 3.0, 1.5, 2.0, 0.7)


@cache
def block_solid(top: float = 0.8) -> Solid:
    """A stone as a frustum on a square base of half-side 1 at y = 0 whose top, at y = 1, has half-side ``top``: four flat sides and a top, ten triangles.

    The texture coordinates are in template units, so a stone scaled to half-sides ``sx`` and ``sz`` shows the picture at that size.
    """
    p: list[tuple[float, float, float]] = []
    n: list[tuple[float, ...]] = []
    t: list[tuple[float, ...]] = []
    uv: list[tuple[float, float]] = []
    h: list[float] = []
    idx: list[int] = []
    corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    for k in range(4):
        (x0, z0), (x1, z1) = corners[k], corners[(k + 1) % 4]
        base = len(p)
        top0, top1 = (x0 * top, 1.0, z0 * top), (x1 * top, 1.0, z1 * top)
        quad = [(x0, 0.0, z0), (x1, 0.0, z1), top1, top0]
        normal = np.cross(np.subtract(quad[1], quad[0]), np.subtract(quad[3], quad[0]))
        normal = normal / np.linalg.norm(normal)
        along = np.subtract(quad[1], quad[0])
        along = along / np.linalg.norm(along)
        for point, u in zip(quad, (-1.0, 1.0, top, -top)):
            p.append(point)
            n.append(tuple(normal))
            t.append(tuple(along))
            uv.append((u, point[1]))
            h.append(point[1])
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    base = len(p)
    for x, z in corners:
        p.append((x * top, 1.0, z * top))
        n.append((0.0, 1.0, 0.0))
        t.append((1.0, 0.0, 0.0))
        uv.append((x * top, z * top))
        h.append(1.0)
    idx += [base, base + 3, base + 2, base, base + 2, base + 1]
    return _solid(p, n, t, uv, h, idx)


def _face_turn(outward: float) -> np.ndarray:
    """The rotation that stands a block on the wall face looking along z by ``outward`` (+1 or -1): its y out of the wall, its x up, its z along the wall."""
    up = 1.0 if outward > 0 else -1.0
    return np.array([[0.0, 0.0, 1.0], [up, 0.0, 0.0], [0.0, outward, 0.0]])


def _splash(y: float) -> float:
    """How much of the damp and the mud thrown up from the ground reaches height ``y``: 1 at the ground, a tenth at a metre."""
    return math.exp(-max(y, 0.0) / 0.55)


def _stone_colour(stream: Stream, y: float, moss: float, light: float = 1.0) -> tuple[float, float, float]:
    """A stone's tint: a random grey-brown, darker and greener toward the ground and where ``moss`` is thick."""
    base = stream.uniform(0.62, 0.95) * light
    damp = _splash(y) * 0.45 + moss * 0.5
    return base * (1.0 - 0.28 * damp), base * (1.0 - 0.06 * damp), base * (1.0 - 0.42 * damp)


def _courses(stamps: Stamps, stream: Stream, rng: np.random.Generator, outward: float, *, detail: int, moss: float,
             mended: tuple[float, float, float, float] | None = None, length: float = 4.0, cover_gap: float = 0.5) -> None:
    """The stones of one face: courses 0.38 m high at the foot and 0.25 m under the coping, each stone 0.3 to 0.75 m long, joints staggered.

    ``cover_gap`` is the share of stones above the foot left out, so that the fieldstone of the core shows between the rest.
    """
    y = 0.0
    row = 0
    half = length / 2.0
    block = block_solid(0.8)
    face = outward * CORE
    turn = _face_turn(outward)
    while y < COPING - 0.08:
        height = 0.38 - 0.13 * (y / COPING)
        height = min(height * stream.child('course', row).uniform(0.85, 1.12), COPING - y)
        x = -half
        while x < half - 0.02:
            s = stream.child('stone', row, int((x + half) * 100))
            width = min(s.uniform(0.3, 0.75) * (1.25 if y < 0.4 else 1.0), half - x)
            if half - x - width < 0.25:
                width = half - x
            cx, cy = x + width / 2.0, y + height / 2.0
            x += width
            if mended and mended[0] < cx < mended[1] and mended[2] < cy < mended[3]:
                continue
            if s.uniform(0.0, 1.0) < cover_gap and y > 0.4:
                continue
            reach = s.uniform(0.035, 0.085) + (0.04 if y < 0.4 else 0.0)
            material = s.choice(FACING, FACING_WEIGHTS)
            sx, sz = width / 2.0 * 0.97, height / 2.0 * 0.94
            stamps.add(material, block, (cx, cy, face - outward * 0.02), scale=(sz, reach + 0.02, sx), rotation=turn,
                       colour=_stone_colour(s, cy, moss), wobble=rng, wobble_amount=0.07, box_uv=True)
        y += height
        row += 1


def _mended(stamps: Stamps, stream: Stream, outward: float, box: tuple[float, float, float, float], moss: float) -> None:
    """Squared blocks laid in courses over the rectangle ``box`` (x0, x1, y0, y1) where the wall was rebuilt."""
    x0, x1, y0, y1 = box
    block = block_solid(0.96)
    turn = _face_turn(outward)
    face = outward * CORE
    y, row = y0, 0
    while y < y1 - 0.02:
        height = min(0.27, y1 - y)
        x = x0 + (0.0 if row % 2 else 0.3)
        first = True
        while x < x1 - 0.02:
            s = stream.child('ashlar', row, int(x * 100))
            width = min(0.62 if not first or row % 2 else 0.3, x1 - x)
            first = False
            cx, cy = x + width / 2.0, y + height / 2.0
            x += width
            stamps.add('stone_blocks', block, (cx, cy, face - outward * 0.01), scale=(height / 2.0 - 0.006, 0.05, width / 2.0 - 0.006), rotation=turn,
                       colour=_stone_colour(s, cy, moss, 1.1), box_uv=True)
        y += height
        row += 1


def _coping(frame: Frame, stamps: Stamps, stream: Stream, rng: np.random.Generator, length: float = 4.0) -> None:
    """Slabs of coping laid along the top: each 0.5 to 0.9 m long, 0.94 m across, a little different in thickness, with a tuft of grass in the joints."""
    half = length / 2.0
    block = block_solid(0.9)
    x, k = -half, 0
    turn = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    while x < half - 0.01:
        s = stream.child('slab', k)
        width = min(s.uniform(0.5, 0.9), half - x)
        if half - x - width < 0.3:
            width = half - x
        thick = s.uniform(0.13, 0.18)
        stamps.add(s.choice(('stone_warm', 'stone_grey', 'stone_blocks'), (2.0, 2.0, 1.0)), block, (x + width / 2.0, COPING + (0.16 - thick) - 0.01, 0.0),
                   scale=(width / 2.0 - 0.006, thick + 0.01, 0.47), rotation=turn, colour=tone(s, 0.8, 1.05, warm=0.0), wobble=rng, wobble_amount=0.025, box_uv=True)
        x += width
        k += 1


def _tufts(stamps: Stamps, stream: Stream, count: int, *, top: bool, outward: float, length: float = 4.0) -> None:
    """Tufts of grass in the joints of the coping (``top``) or at the foot of the wall on the side ``outward``."""
    for k in range(count):
        s = stream.child('tuft', int(top), int(outward), k)
        x = s.uniform(-length / 2.0 + 0.1, length / 2.0 - 0.1)
        z = s.uniform(-0.4, 0.4) if top else outward * s.uniform(0.38, 0.62)
        y = COPING + 0.14 if top else 0.1
        stamps.cards(s.choice(('leaf_light', 'leaf', 'leaf_light')), (x, y, z), s.uniform(0.22, 0.4), s.uniform(0.16, 0.3), yaw=s.uniform(0, 3), count=2,
                     colour=tone(s, 0.7, 1.0, warm=0.1))


def _foot(stamps: Stamps, stream: Stream, rng: np.random.Generator, *, spill: bool, detail: int, length: float = 4.0) -> None:
    """Fallen stones and grass at the foot of both faces; with ``spill`` a heap of them where a few have come off the top."""
    small = block_solid(0.7)
    for outward in (1.0, -1.0):
        for k in range(10 if detail == 0 else 0):
            s = stream.child('rubble', int(outward), k)
            size = s.uniform(0.05, 0.13)
            x = s.uniform(-length / 2.0, length / 2.0)
            z = outward * (CORE + 0.1 + s.uniform(0.0, 0.25))
            stamps.add(s.choice(FACING), small, (x, 0.0, z), scale=(size, size * 0.8, size * s.uniform(0.9, 1.5)), roll=s.uniform(0.0, 6.28),
                       colour=_stone_colour(s, 0.05, 0.4), wobble=rng, wobble_amount=0.08, box_uv=True)
        if detail == 0:
            _tufts(stamps, stream, 16, top=False, outward=outward, length=length)
    if spill and detail < 2:
        for k in range(26 if detail == 0 else 8):
            s = stream.child('spill', k)
            size = s.uniform(0.09, 0.2)
            x = 0.6 + s.uniform(-0.7, 0.7) * (1.0 - k / 40.0)
            z = CORE + 0.1 + abs(s.uniform(-0.2, 0.3)) * (1.0 - 0.5 * k / 26.0)
            y = 0.02 + (0.25 - 0.25 * abs(x - 0.6) / 0.7) * s.uniform(0.2, 1.0)
            stamps.add(s.choice(FACING), small, (x, y, z), scale=(size, size * 0.75, size * s.uniform(0.9, 1.4)), roll=s.uniform(0.0, 6.28),
                       axis=(s.uniform(-0.3, 0.3), 1.0, s.uniform(-0.3, 0.3)), colour=_stone_colour(s, y, 0.5), wobble=rng, wobble_amount=0.08, box_uv=True)


def _ivy(stamps: Stamps, stream: Stream, *, detail: int, centre: float, spread: float) -> None:
    """Ivy on the outside face: leaf cards thick at the foot around ``centre`` and thinning up to 2.4 m, with a woody stem climbing through them."""
    count = 150 if detail == 0 else 14
    face = CORE + 0.07
    stem_x = centre
    for k in range(count):
        s = stream.child('ivy', k)
        y = (s.uniform(0.0, 1.0) ** 1.5) * 2.5
        reach = spread * (1.2 - 0.5 * y / 2.5)
        x = centre + s.uniform(-1.0, 1.0) * reach + 0.25 * math.sin(y * 2.3)
        size = s.uniform(0.34, 0.6) * (1.0 if detail == 0 else 2.2)
        x = max(-2.0 + size * 0.7, min(2.0 - size * 0.7, x))
        y = max(y, size * 0.7)
        roll = s.uniform(0.0, 6.28)
        c, sn = math.cos(roll), math.sin(roll)
        tilt = s.uniform(-0.25, 0.25)
        turn = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.0, 0.0], [0.0, math.cos(tilt), -math.sin(tilt)],
                                                                                    [0.0, math.sin(tilt), math.cos(tilt)]])
        stamps.card(s.choice(('ivy', 'ivy_light', 'ivy')), (x, y, face + 0.03 + 0.04 * s.uniform(0.0, 1.0)), size, size * 0.9, turn,
                    colour=tone(s, 0.65, 1.0, warm=0.0))
    if detail == 0:
        for k in range(5):
            s = stream.child('stem', k)
            x0 = stem_x + s.uniform(-0.25, 0.25)
            points = [(x0 + 0.1 * math.sin(y * 3.0 + k), y, face + 0.02) for y in np.linspace(0.0, 2.4 * s.uniform(0.6, 1.0), 7)]
            for a, b in zip(points, points[1:]):
                stamps.rod('oak_dark', a, b, 0.012, 0.011, sides=4, caps='none', colour=(0.7, 0.62, 0.5))


def _moss(stamps: Stamps, stream: Stream, outward: float, count: int) -> None:
    """Patches of moss as flat cards on the stone, thick in the lower third and along the coping."""
    for k in range(count):
        s = stream.child('moss', int(outward), k)
        y = s.uniform(0.05, 0.9) if s.uniform(0.0, 1.0) < 0.75 else s.uniform(2.3, 2.58)
        x = s.uniform(-1.9, 1.9)
        size = s.uniform(0.2, 0.45)
        stamps.card('leaf_dark', (x, y, outward * (CORE + 0.09)), size, size * 0.6, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0 if outward > 0 else -1.0]]),
                    colour=(0.55, 0.8, 0.45))


def build_bay(frame: Frame, variant: str) -> None:
    """One bay of the wall; ``variant`` is ``'a'``, ``'b'``, ``'ivy'``, ``'c'`` or ``'mended'``."""
    detail = frame.detail
    stream = Stream(SEED, 'wall_bay', variant)
    half = 2.0
    moss = {'a': 0.15, 'b': 0.3, 'ivy': 0.2, 'c': 0.75, 'mended': 0.1}[variant]
    mended = (-0.2, 1.1, 0.5, 1.95) if variant == 'mended' else None
    if detail >= 2:
        frame.box('fieldstone', np.array([-half, 0.0, -0.45]), EYE, (2 * half, HEIGHT, 0.9), faces='xXyYzZ', long_axis=0)
        return
    # the core is fieldstone like the tower's wall and shows between the facing stones
    frame.box('fieldstone', np.array([-half, 0.0, -CORE]), EYE, (2 * half, COPING, 2 * CORE), faces='zZ', long_axis=0,
              color=(0.8, 0.78, 0.74))
    if detail == 1:
        for sign in (-1.0, 1.0):
            frame.box('stone_warm', np.array([-half, 0.0, sign * CORE - (0.0 if sign > 0 else 0.07)]), EYE, (2 * half, 0.4, 0.07), faces='zZyY')
        frame.box('stone_warm', np.array([-half, COPING - 0.01, -0.47]), EYE, (2 * half, 0.17, 0.94), faces='yY', long_axis=0)
        if variant == 'ivy':
            frame.quad('ivy', (-1.4, 0.0, CORE + 0.04), (0.2, 0.0, CORE + 0.04), (0.2, 2.3, CORE + 0.04), (-1.4, 2.3, CORE + 0.04), cell=4.0)
        return
    rng = noise(stream.child('shape'))
    with Stamps(frame) as stamps:
        for outward in (1.0, -1.0):
            _courses(stamps, stream.child('face', int(outward)), rng, outward, detail=detail, moss=moss,
                     mended=mended if outward > 0 else None)
        if mended:
            _mended(stamps, stream.child('mend'), 1.0, mended, moss)
        _coping(frame, stamps, stream.child('coping'), rng)
        _tufts(stamps, stream.child('top'), 7 if variant == 'c' else 3, top=True, outward=1.0)
        _foot(stamps, stream.child('foot'), rng, spill=variant == 'c', detail=detail)
        _moss(stamps, stream.child('moss'), 1.0, 10 if variant == 'c' else 0)
        _moss(stamps, stream.child('moss'), -1.0, 6 if variant == 'c' else 0)
        if variant == 'ivy':
            _ivy(stamps, stream.child('ivy'), detail=detail, centre=-0.6, spread=1.1)
    if variant == 'mended':
        # an iron tie plate in the mended length, and the pin that holds a beam end
        for x in (-0.1, 0.9):
            frame.box('iron', np.array([x - 0.15, 1.25, CORE + 0.05]), EYE, (0.3, 0.06, 0.03))
            frame.box('iron', np.array([x - 0.03, 1.12, CORE + 0.05]), EYE, (0.06, 0.34, 0.03))


def _variant(name: str) -> Callable[[Frame], None]:
    """The builder of the bay ``name`` (``'a'``, ``'b'``, ``'ivy'``, ``'c'`` or ``'mended'``)."""
    return partial(build_bay, variant=name)


BAY_VARIANTS: dict[str, Callable[[Frame], None]] = {'wall_bay_%s' % v: _variant(v) for v in ('a', 'b', 'ivy', 'c', 'mended')}


def _quoins(stamps: Stamps, stream: Stream, rng: np.random.Generator, half: float, y1: float) -> None:
    """Long and short quoins up the four corners of a pier, alternating which face the long side is on."""
    block = block_solid(0.97)
    y, row = 0.34, 0
    while y < y1 - 0.1:
        height = 0.3 if row % 3 else 0.36
        height = min(height, y1 - y)
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                s = stream.child('quoin', row, int(sx), int(sz))
                long_x = (row + (0 if sx * sz > 0 else 1)) % 2 == 0
                lx, lz = (0.62, 0.34) if long_x else (0.34, 0.62)
                cx, cz = sx * (half - lx / 2.0 + 0.01), sz * (half - lz / 2.0 + 0.01)
                stamps.add('stone_warm', block, (cx, y + 0.002, cz), scale=(lx / 2.0 - 0.008, height - 0.008, lz / 2.0 - 0.008),
                           rotation=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), colour=_stone_colour(s, y, 0.1, 1.1),
                           wobble=rng, wobble_amount=0.015, box_uv=True)
        y += height
        row += 1


def build_pier(frame: Frame) -> None:
    """A square ashlar pier 1.3 m across and 3.3 m to its cap, with a splayed foot, quoins up its corners, and a pyramid cap with a ball."""
    detail = frame.detail
    half = PIER / 2.0
    stream = Stream(SEED, 'wall_pier')
    top = PIER_HEIGHT
    if detail >= 2:
        frame.box('stone_blocks', np.array([-half, 0.0, -half]), EYE, (PIER, top, PIER), faces='xXzZ')
        frame.box('stone_warm', np.array([-half - 0.08, top, -half - 0.08]), EYE, (PIER + 0.16, 0.5, PIER + 0.16), faces='xXyYzZ')
        return
    # the shaft is ashlar by its texture; at detail 0 quoins stand at its corners
    frame.box('stone_blocks', np.array([-half, 0.3, -half]), EYE, (PIER, top - 0.3, PIER), faces='xXzZ', color=(0.92, 0.9, 0.86))
    obox(frame, 'stone_warm', (0.0, 0.18, 0.0), np.eye(3), (half + 0.1, 0.18, half + 0.1), bevel=0.05, grain=0, faces='xXyYzZ')
    if detail == 0:
        rng = noise(stream.child('shape'))
        with Stamps(frame) as stamps:
            _quoins(stamps, stream.child('quoins'), rng, half, top)
            for k in range(7):
                s = stream.child('tuft', k)
                angle = s.uniform(0.0, 6.28)
                stamps.cards('leaf_light', (math.cos(angle) * (half + 0.18), 0.1, math.sin(angle) * (half + 0.18)), s.uniform(0.25, 0.4), s.uniform(0.2, 0.3),
                             yaw=s.uniform(0, 3), count=2, colour=tone(s, 0.7, 1.0))
    # the cap: a square slab, a stepped pyramid and a ball
    obox(frame, 'stone_warm', (0.0, top + 0.08, 0.0), np.eye(3), (half + 0.1, 0.08, half + 0.1), bevel=0.03, grain=0, faces='xXyYzZ')
    if detail == 0:
        with Stamps(frame) as stamps:
            stamps.add('stone_warm', block_solid(0.3), (0.0, top + 0.16, 0.0), scale=(half + 0.02, 0.34, half + 0.02), rotation=np.eye(3))
            stamps.ball('stone_warm', (0.0, top + 0.58, 0.0), 0.11, sides=10, rings=6)
    else:
        frame.box('stone_warm', np.array([-half * 0.7, top + 0.16, -half * 0.7]), EYE, (half * 1.4, 0.3, half * 1.4), faces='xXyYzZ')


def build_collider(frame: Frame) -> None:
    """The solid a walker meets in place of a bay: a box 4 m by 0.6 m by 2.7 m inside the core, twelve triangles, hidden by the facing stones and the coping."""
    frame.box('stone_rubble', np.array([-2.0, 0.0, -0.3]), EYE, (4.0, 2.7, 0.6), faces='xXzZY')
