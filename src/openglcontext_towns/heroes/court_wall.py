"""The curtain wall of the Wyvern's Nest's court: the fortress wall of fieldstone bays and ashlar buttresses, and the shapes they are laid from.

A bay is 4 m long along its own x, 1.4 m thick, with its outside toward +z and its centre on the ground at the origin. Its
rubble core is faced on both sides with single stones stamped from one template (:func:`block_solid`) up to the wall-walk at
4.0 m. The walk is flagged 0.95 m wide with nothing on its inner edge. On the outer edge stands the parapet: a wall to 4.4 m
and above it three merlons 0.85 m wide with three embrasures 0.48 m wide to a height of 5.1 m. Variants differ in what the
centuries have done to them: plain, mossy, ivy, a length mended in squared blocks, merlons shattered to stumps or gone with rubble
in the walk and scorch marks, arrow loops through the wall, an arrow loop blocked with newer masonry, and the scar of a stair that was
filled in. A buttress is 1.4 m along the wall and 1.9 m across it, 4.0 m high with quoins and a sloped cap. Detail 1 is the
core, the walk and the merlons as boxes; detail 2 is one box.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.court import BAY, HEIGHT, MERLON, PIER_ACROSS, PIER_ALONG, SILL, WALK
from openglcontext_towns.heroes.furnishings_base import extrude, obox
from openglcontext_towns.heroes.grounds import SEED, Solid, Stamps, _solid, noise, tone
from openglcontext_towns.parts import EYE
from openglcontext_towns.rng import Stream

__all__ = ['block_solid', 'build_bay', 'build_collider', 'build_pier', 'BAY_VARIANTS', 'VARIANTS', 'Variant', 'CORE', 'COPING', 'COLLIDER_PATTERNS',
           'merlon_x', 'PARAPET_INNER', 'PARAPET_OUTER', 'paint_walk', 'paint_parapet']

#: Half the thickness of the rubble core: the facing stones stand a little proud of it. The wall's thickness is 1.4 m.
CORE = 0.62
#: The top of the wall below the walk; the height a gate's wall carries to.
COPING = WALK
#: The parapet's inner face and outer face (z).
PARAPET_INNER, PARAPET_OUTER = 0.25, 0.7

FACING = ('stone_warm', 'stone_grey', 'stone_blocks', 'stone_rubble', 'stone_granite')
FACING_WEIGHTS = (3.0, 3.0, 1.5, 2.0, 0.7)


@dataclass(frozen=True)
class Variant:
    """What has happened to a bay: moss (0 to 1), ivy on the outside, a length mended in squared blocks, a heap of fallen stone, the state of its three
    merlons (``'f'`` whole, ``'s'`` a stump, ``'m'`` missing), scorched places (x, y, radius), arrow loops (x), a blocked loop (x) and the scar of a stair."""

    moss: float = 0.15
    ivy: bool = False
    mended: tuple[float, float, float, float] | None = None
    spill: bool = False
    merlons: str = 'fff'
    soot: tuple[tuple[float, float, float], ...] = ()
    loops: tuple[float, ...] = ()
    blocked: float | None = None
    scar: bool = False
    rubble: int = 0


VARIANTS: dict[str, Variant] = {
    'a': Variant(),
    'b': Variant(moss=0.3),
    'ivy': Variant(moss=0.2, ivy=True),
    'c': Variant(moss=0.75, spill=True, merlons='fsf'),
    'mended': Variant(moss=0.1, mended=(-0.2, 1.1, 0.5, 1.95)),
    'broken_a': Variant(moss=0.3, merlons='sfm', soot=((-0.4, 4.7, 0.9), (0.2, 3.4, 0.7)), rubble=14),
    'broken_b': Variant(moss=0.2, merlons='mfs', soot=((1.0, 4.6, 0.8),), rubble=10),
    'loops': Variant(moss=0.2, loops=(-1.0, 1.0), soot=((-1.0, 3.2, 0.5),)),
    'blocked': Variant(moss=0.25, merlons='ffs', blocked=0.3, rubble=4),
    'scar': Variant(moss=0.2, scar=True),
}

#: The merlon patterns that need a collider of their own.
COLLIDER_PATTERNS = tuple(sorted({v.merlons for v in VARIANTS.values()}))


def merlon_x(k: int, length: float = BAY) -> float:
    """The centre along the bay of its ``k``-th merlon (0 to 2): the embrasures fall on the joints between bays."""
    pitch = length / 3.0
    return -length / 2.0 + pitch * (k + 0.5)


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


def _soot(spots: Sequence[tuple[float, float, float]], x: float, y: float) -> float:
    """The share (0 to 1) of ``x``, ``y`` covered by scorching, from the blackened places ``spots`` of (x, y, radius)."""
    return min(1.0, sum(math.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (r * r)) for sx, sy, r in spots))


def _stone_colour(stream: Stream, y: float, moss: float, light: float = 1.0, soot: float = 0.0) -> tuple[float, float, float]:
    """A stone's tint: a random grey-brown, darker and greener toward the ground and where ``moss`` is thick, and black where ``soot`` is."""
    base = stream.uniform(0.62, 0.95) * light * (1.0 - 0.68 * soot)
    damp = _splash(y) * 0.45 + moss * 0.5
    return base * (1.0 - 0.28 * damp), base * (1.0 - 0.06 * damp), base * (1.0 - 0.42 * damp)


def _inside(x: float, y: float, boxes: Sequence[tuple[float, float, float, float]]) -> bool:
    return any(x0 < x < x1 and y0 < y < y1 for x0, x1, y0, y1 in boxes)


def _courses(stamps: Stamps, stream: Stream, rng: np.random.Generator, outward: float, *, top: float, moss: float, soot: Sequence[tuple[float, float, float]],
             skips: Sequence[tuple[float, float, float, float]] = (), length: float = BAY, cover_gap: float = 0.5) -> None:
    """The stones of one face up to ``top``: courses 0.38 m high at the foot and 0.25 m under the top, each stone 0.3 to 0.75 m long, joints staggered.

    ``cover_gap`` is the share of stones above the foot left out so that the fieldstone of the core shows between the rest; ``skips`` are rectangles
    (x0, x1, y0, y1) that are left bare.
    """
    y = 0.0
    row = 0
    half = length / 2.0
    block = block_solid(0.8)
    face = outward * CORE
    turn = _face_turn(outward)
    while y < top - 0.08:
        height = 0.38 - 0.13 * (y / top)
        height = min(height * stream.child('course', row).uniform(0.85, 1.12), top - y)
        x = -half
        while x < half - 0.02:
            s = stream.child('stone', row, int((x + half) * 100))
            width = min(s.uniform(0.3, 0.75) * (1.25 if y < 0.4 else 1.0), half - x)
            if half - x - width < 0.25:
                width = half - x
            cx, cy = x + width / 2.0, y + height / 2.0
            x += width
            if _inside(cx, cy, skips) or (s.uniform(0.0, 1.0) < cover_gap and y > 0.4):
                continue
            reach = s.uniform(0.035, 0.085) + (0.04 if y < 0.4 else 0.0)
            stamps.add(s.choice(FACING, FACING_WEIGHTS), block, (cx, cy, face - outward * 0.02), scale=(height / 2.0 * 0.94, reach + 0.02, width / 2.0 * 0.97),
                       rotation=turn, colour=_stone_colour(s, cy, moss, soot=_soot(soot, cx, cy)), wobble=rng, wobble_amount=0.07, box_uv=True)
        y += height
        row += 1


def _ashlar(stamps: Stamps, stream: Stream, outward: float, box: tuple[float, float, float, float], moss: float, *, light: float = 1.1, depth: float = 0.05) -> None:
    """Squared blocks laid in courses over the rectangle ``box`` (x0, x1, y0, y1) of a face: newer masonry in an older wall."""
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
            stamps.add('stone_blocks', block, (cx, cy, face - outward * 0.01), scale=(height / 2.0 - 0.006, depth, width / 2.0 - 0.006), rotation=turn,
                       colour=_stone_colour(s, cy, moss, light), box_uv=True)
        y += height
        row += 1


def _tufts(stamps: Stamps, stream: Stream, count: int, *, y: float, z0: float, z1: float, length: float = BAY) -> None:
    """Tufts of grass at height ``y`` between ``z0`` and ``z1``."""
    for k in range(count):
        s = stream.child('tuft', int(y * 10), k)
        stamps.cards(s.choice(('leaf_light', 'leaf', 'leaf_light')), (s.uniform(-length / 2.0 + 0.1, length / 2.0 - 0.1), y, s.uniform(z0, z1)), s.uniform(0.22, 0.4),
                     s.uniform(0.16, 0.3), yaw=s.uniform(0, 3), count=2, colour=tone(s, 0.7, 1.0, warm=0.1))


def _foot(stamps: Stamps, stream: Stream, rng: np.random.Generator, *, spill: bool, detail: int, length: float = BAY) -> None:
    """Fallen stones and grass at the foot of both faces; with ``spill`` a heap of them where a few have come off the top."""
    small = block_solid(0.7)
    for outward in (1.0, -1.0):
        for k in range(10 if detail == 0 else 0):
            s = stream.child('rubble', int(outward), k)
            size = s.uniform(0.05, 0.13)
            stamps.add(s.choice(FACING), small, (s.uniform(-length / 2.0, length / 2.0), 0.0, outward * (CORE + 0.1 + s.uniform(0.0, 0.25))),
                       scale=(size, size * 0.8, size * s.uniform(0.9, 1.5)), roll=s.uniform(0.0, 6.28), colour=_stone_colour(s, 0.05, 0.4), wobble=rng,
                       wobble_amount=0.08, box_uv=True)
        if detail == 0:
            for k in range(16):
                s = stream.child('foot-tuft', int(outward), k)
                stamps.cards(s.choice(('leaf_light', 'leaf')), (s.uniform(-length / 2.0 + 0.1, length / 2.0 - 0.1), 0.1, outward * s.uniform(0.62, 0.9)),
                             s.uniform(0.22, 0.4), s.uniform(0.16, 0.3), yaw=s.uniform(0, 3), count=2, colour=tone(s, 0.7, 1.0, warm=0.1))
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
    """Ivy on the outside face: leaf cards thick at the foot around ``centre`` and thinning up to 3.4 m, with woody stems climbing through them."""
    count = 190 if detail == 0 else 14
    face = CORE + 0.07
    for k in range(count):
        s = stream.child('ivy', k)
        y = (s.uniform(0.0, 1.0) ** 1.5) * 3.4
        reach = spread * (1.2 - 0.5 * y / 3.4)
        x = centre + s.uniform(-1.0, 1.0) * reach + 0.25 * math.sin(y * 2.3)
        size = s.uniform(0.34, 0.6) * (1.0 if detail == 0 else 2.2)
        x = max(-2.0 + size * 0.7, min(2.0 - size * 0.7, x))
        y = max(y, size * 0.7)
        roll = s.uniform(0.0, 6.28)
        c, sn = math.cos(roll), math.sin(roll)
        tilt = s.uniform(-0.25, 0.25)
        turn = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.0, 0.0], [0.0, math.cos(tilt), -math.sin(tilt)], [0.0, math.sin(tilt), math.cos(tilt)]])
        stamps.card(s.choice(('ivy', 'ivy_light', 'ivy')), (x, y, face + 0.03 + 0.04 * s.uniform(0.0, 1.0)), size, size * 0.9, turn, colour=tone(s, 0.65, 1.0, warm=0.0))
    if detail == 0:
        for k in range(5):
            s = stream.child('stem', k)
            x0 = centre + s.uniform(-0.25, 0.25)
            points = [(x0 + 0.1 * math.sin(y * 3.0 + k), y, face + 0.02) for y in np.linspace(0.0, 3.2 * s.uniform(0.6, 1.0), 7)]
            for a, b in zip(points, points[1:]):
                stamps.rod('oak_dark', a, b, 0.012, 0.011, sides=4, caps='none', colour=(0.7, 0.62, 0.5))


def _cells(x0: float, x1: float, y0: float, y1: float, openings: Sequence[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    """The rectangles of a wall between ``x0`` and ``x1``, ``y0`` and ``y1`` that lie outside every opening ``(xa, xb, ya, yb)``."""
    xs = sorted({x0, x1, *(o[0] for o in openings if x0 < o[0] < x1), *(o[1] for o in openings if x0 < o[1] < x1)})
    ys = sorted({y0, y1, *(o[2] for o in openings if y0 < o[2] < y1), *(o[3] for o in openings if y0 < o[3] < y1)})
    out = []
    for xa, xb in zip(xs, xs[1:]):
        for ya, yb in zip(ys, ys[1:]):
            cx, cy = (xa + xb) / 2, (ya + yb) / 2
            if not any(o[0] < cx < o[1] and o[2] < cy < o[3] for o in openings):
                out.append((xa, xb, ya, yb))
    return out


def _core(frame: Frame, top: float, openings: Sequence[tuple[float, float, float, float]], length: float = BAY) -> None:
    """The fieldstone core up to ``top``: two faces, or boxes around the ``openings`` where the wall is cut through."""
    if not openings:
        frame.box('fieldstone', np.array([-length / 2, 0.0, -CORE]), EYE, (length, top, 2 * CORE), faces='zZ', long_axis=0, color=(0.8, 0.78, 0.74))
        return
    for xa, xb, ya, yb in _cells(-length / 2, length / 2, 0.0, top, openings):
        frame.box('fieldstone', np.array([xa, ya, -CORE]), EYE, (xb - xa, yb - ya, 2 * CORE), faces='xXyYzZ', long_axis=0, color=(0.8, 0.78, 0.74))


def _loop_dressings(frame: Frame, x: float, y0: float, y1: float, *, open_through: bool) -> None:
    """The dressed stones round an arrow loop 0.14 m wide: jambs, sill and lintel on both faces, and the splayed reveal inside; with ``open_through`` false the loop is filled."""
    for sign in (-1.0, 1.0):
        z = sign * (CORE + 0.04)
        for dx in (-0.14, 0.14):
            frame.box('stone_blocks', np.array([x + dx - 0.07, y0 - 0.1, z - 0.04]), EYE, (0.14, y1 - y0 + 0.2, 0.08), faces='xXyYzZ', long_axis=1)
        frame.box('stone_blocks', np.array([x - 0.21, y1 + 0.1, z - 0.04]), EYE, (0.42, 0.12, 0.08), faces='xXyYzZ', long_axis=0)
        frame.box('stone_blocks', np.array([x - 0.21, y0 - 0.2, z - 0.04]), EYE, (0.42, 0.1, 0.08), faces='xXyYzZ', long_axis=0)
        if not open_through:
            frame.box('stone_blocks', np.array([x - 0.07, y0 - 0.1, z - 0.03]), EYE, (0.14, y1 - y0 + 0.2, 0.05), faces='zZ', long_axis=1, color=(1.15, 1.12, 1.05))


def paint_walk(frame: Frame, stream: Stream, rng: np.random.Generator, *, x0: float, x1: float, rubble: int = 0, detail: int = 0) -> None:
    """The wall-walk between ``x0`` and ``x1``: flagging at 4.0 m 0.95 m wide, tufts in the joints and fallen stones where ``rubble`` is more than 0."""
    length = x1 - x0
    mid = (x0 + x1) / 2.0
    frame.box('flagstone', np.array([x0, WALK - 0.1, -CORE - 0.08]), EYE, (length, 0.1, PARAPET_INNER + CORE + 0.08), faces='yY', long_axis=0, color=(0.85, 0.82, 0.78))
    if detail > 0:
        return
    with Stamps(frame) as st:
        _tufts(st, stream.child('walk'), max(2, int(length * 1.5)), y=WALK + 0.02, z0=-0.4, z1=0.2, length=length)
        small = block_solid(0.7)
        for k in range(rubble):
            s = stream.child('fallen', k)
            size = s.uniform(0.06, 0.2)
            st.add(s.choice(FACING), small, (mid + s.uniform(-length / 2.0, length / 2.0) * 0.95, WALK, s.uniform(-0.55, 0.45)), scale=(size, size * 0.8, size * s.uniform(0.9, 1.5)),
                   roll=s.uniform(0.0, 6.28), axis=(s.uniform(-0.2, 0.2), 1.0, s.uniform(-0.2, 0.2)), colour=_stone_colour(s, WALK, 0.3, 0.9), wobble=rng,
                   wobble_amount=0.1, box_uv=True)


def paint_parapet(frame: Frame, stream: Stream, rng: np.random.Generator, states: str, *, soot: Sequence[tuple[float, float, float]] = (), detail: int = 0,
                  x0: float = -BAY / 2, x1: float = BAY / 2) -> None:
    """The parapet along the outer edge from ``x0`` to ``x1``: a wall 0.45 m thick to the embrasures' sills at 4.4 m, with its merlons (``states`` gives each:
    whole, a stump, or missing) to 5.1 m; each merlon is capped with a slab, whole or broken."""
    length = x1 - x0
    sill_h = SILL - WALK
    frame.box('fieldstone', np.array([x0, WALK, PARAPET_INNER]), EYE, (length, sill_h, PARAPET_OUTER - PARAPET_INNER), faces='xXzZyY', long_axis=0, color=(0.8, 0.78, 0.74))
    if detail >= 1:
        for k, state in enumerate(states):
            cx = merlon_x(k) if (x0, x1) == (-BAY / 2, BAY / 2) else x0 + (x1 - x0) * (k + 0.5) / len(states)
            h = HEIGHT - SILL if state == 'f' else 0.35 if state == 's' else 0.0
            if h > 0:
                frame.box('fieldstone', np.array([cx - MERLON / 2, SILL, PARAPET_INNER]), EYE, (MERLON, h, PARAPET_OUTER - PARAPET_INNER), faces='xXyYzZ', long_axis=0,
                          color=(0.8, 0.78, 0.74))
        return
    block = block_solid(0.9)
    turn = np.eye(3)
    rubble_block = block_solid(0.7)
    with Stamps(frame) as st:
        for k, state in enumerate(states):
            cx = merlon_x(k) if (x0, x1) == (-BAY / 2, BAY / 2) else x0 + (x1 - x0) * (k + 0.5) / len(states)
            s = stream.child('merlon', k)
            scorch = _soot(soot, cx, SILL + 0.3)
            # the sill: a coping slab on the parapet wall under each embrasure and the merlon
            if state == 'f':
                frame.box('fieldstone', np.array([cx - MERLON / 2, SILL, PARAPET_INNER]), EYE, (MERLON, HEIGHT - SILL - 0.1, PARAPET_OUTER - PARAPET_INNER), faces='xXzZ',
                          long_axis=0, color=tuple(c * (1.0 - 0.6 * scorch) for c in (0.8, 0.78, 0.74)))
                st.add('stone_grey', block, (cx, HEIGHT - 0.12, (PARAPET_INNER + PARAPET_OUTER) / 2.0), scale=(MERLON / 2 + 0.03, 0.12, 0.26 * 0.9 + 0.03), rotation=turn,
                       colour=_stone_colour(s, 5.0, 0.15, 1.0, scorch), wobble=rng, wobble_amount=0.02, box_uv=True)
                for row in range(3):
                    for col in range(2):
                        t = s.child('face', row, col)
                        st.add(t.choice(FACING), block_solid(0.8), (cx - MERLON / 4 + col * MERLON / 2 + t.uniform(-0.04, 0.04), SILL + 0.14 + row * 0.27, PARAPET_OUTER - 0.02),
                               scale=(0.12, t.uniform(0.04, 0.08), MERLON / 4 * 0.96), rotation=_face_turn(1.0), colour=_stone_colour(t, SILL + row * 0.27, 0.1, 1.0, scorch),
                               wobble=rng, wobble_amount=0.05, box_uv=True)
            elif state == 's':
                # a stump: the lower courses of the merlon and a few stones off the top
                frame.box('fieldstone', np.array([cx - MERLON / 2 + 0.05, SILL, PARAPET_INNER + 0.05]), EYE, (MERLON - 0.1, 0.22, PARAPET_OUTER - PARAPET_INNER - 0.1), faces='xXzZ',
                          long_axis=0, color=(0.7, 0.68, 0.64))
                for j in range(6):
                    t = s.child('stump', j)
                    size = t.uniform(0.1, 0.18)
                    st.add(t.choice(FACING), rubble_block, (cx + t.uniform(-0.35, 0.35), SILL + 0.18, t.uniform(PARAPET_INNER + 0.08, PARAPET_OUTER - 0.08)),
                           scale=(size, t.uniform(0.07, 0.15), size * 0.9), roll=t.uniform(0, 6.28), axis=(t.uniform(-0.2, 0.2), 1.0, t.uniform(-0.2, 0.2)),
                           colour=_stone_colour(t, 4.6, 0.2, 0.9, scorch), wobble=rng, wobble_amount=0.1, box_uv=True)
            else:
                for j in range(3):
                    t = s.child('chip', j)
                    st.add(t.choice(FACING), rubble_block, (cx + t.uniform(-0.3, 0.3), SILL, t.uniform(PARAPET_INNER + 0.1, PARAPET_OUTER - 0.1)), scale=(0.1, 0.05, 0.1),
                           roll=t.uniform(0, 6.28), colour=_stone_colour(t, 4.4, 0.2, 0.9, scorch), wobble=rng, wobble_amount=0.1, box_uv=True)
        # a coping along the sill, as slabs
        x = x0
        k = 0
        while x < x1 - 0.01:
            t = stream.child('sill', k)
            w = min(t.uniform(0.45, 0.75), x1 - x)
            if x1 - x - w < 0.2:
                w = x1 - x
            st.add('stone_grey', block, ((x + x + w) / 2, SILL - 0.06, (PARAPET_INNER + PARAPET_OUTER) / 2), scale=(w / 2 - 0.006, 0.07, 0.26), rotation=turn,
                   colour=_stone_colour(t, 4.4, 0.15, 1.0), wobble=rng, wobble_amount=0.02, box_uv=True)
            x += w
            k += 1


def build_bay(frame: Frame, variant: str) -> None:
    """One bay of the wall; ``variant`` names an entry of :data:`VARIANTS`."""
    detail = frame.detail
    v = VARIANTS[variant]
    stream = Stream(SEED, 'wall_bay', variant)
    half = BAY / 2
    if detail >= 2:
        frame.box('fieldstone', np.array([-half, 0.0, -0.7]), EYE, (BAY, HEIGHT, 1.4), faces='xXyYzZ', long_axis=0)
        return
    openings = [(x - 0.07, x + 0.07, 2.4, 3.4) for x in v.loops]
    if v.blocked is not None:
        openings = []
    _core(frame, WALK, openings)
    rng = noise(stream.child('shape'))
    paint_walk(frame, stream, rng, x0=-half, x1=half, rubble=v.rubble, detail=detail)
    paint_parapet(frame, stream, rng, v.merlons, soot=v.soot, detail=detail)
    if detail == 1:
        for x in v.loops:
            _loop_dressings(frame, x, 2.4, 3.4, open_through=True)
        if variant == 'ivy':
            frame.quad('ivy', (-1.4, 0.0, CORE + 0.04), (0.2, 0.0, CORE + 0.04), (0.2, 3.2, CORE + 0.04), (-1.4, 3.2, CORE + 0.04), cell=4.0)
        return
    skips: list[tuple[float, float, float, float]] = [(x - 0.35, x + 0.35, 2.2, 3.6) for x in v.loops]
    if v.blocked is not None:
        skips.append((v.blocked - 0.35, v.blocked + 0.35, 2.2, 3.6))
    if v.mended:
        skips.append(v.mended)
    inner_skips = list(skips)
    if v.scar:
        inner_skips.append((-1.9, 1.9, 0.2, 3.95))
    with Stamps(frame) as stamps:
        _courses(stamps, stream.child('face', 1), rng, 1.0, top=WALK, moss=v.moss, soot=v.soot, skips=skips)
        _courses(stamps, stream.child('face', -1), rng, -1.0, top=WALK, moss=v.moss, soot=(), skips=inner_skips)
        if v.mended:
            _ashlar(stamps, stream.child('mend'), 1.0, v.mended, v.moss)
        if v.scar:
            _stair_scar(stamps, stream.child('scar'), rng, v.moss)
        _foot(stamps, stream.child('foot'), rng, spill=v.spill, detail=detail)
        if v.ivy:
            _ivy(stamps, stream.child('ivy'), detail=detail, centre=-0.6, spread=1.1)
        # soot rising from the embrasures and the loops
        for k, (sx, sy, r) in enumerate(v.soot):
            if sy > WALK - 0.4:
                continue
            for j in range(3):
                s = stream.child('streak', k, j)
                x = sx + s.uniform(-r, r) * 0.6
                stamps.rod('plain_dark', (x, sy - 0.5, CORE + 0.1), (x + s.uniform(-0.05, 0.05), sy + 0.7, CORE + 0.1), 0.03, 0.012, sides=3, caps='none', smooth=False,
                           colour=(0.9, 0.9, 0.9))
    for x in v.loops:
        _loop_dressings(frame, x, 2.4, 3.4, open_through=True)
    if v.blocked is not None:
        _loop_dressings(frame, v.blocked, 2.4, 3.4, open_through=False)
    if variant == 'mended':
        for x in (-0.1, 0.9):
            frame.box('iron', np.array([x - 0.15, 1.25, CORE + 0.05]), EYE, (0.3, 0.06, 0.03))
            frame.box('iron', np.array([x - 0.03, 1.12, CORE + 0.05]), EYE, (0.06, 0.34, 0.03))


def _stair_scar(stamps: Stamps, stream: Stream, rng: np.random.Generator, moss: float) -> None:
    """Where the garrison's stair against the inner face was taken away: newer blocks in a diagonal band the stair's width and the stubs of its steps' supports above."""
    turn = _face_turn(-1.0)
    block = block_solid(0.96)
    face = -CORE
    for k in range(13):
        s = stream.child('band', k)
        x = -1.8 + 0.235 * k
        y = 0.25 + 0.235 * k
        for j in range(3):
            stamps.add('stone_blocks', block, (x + j * 0.2, y - 0.1 + 0.2 * j, face + 0.01), scale=(0.1, 0.05, 0.1), rotation=turn, colour=_stone_colour(s, y, moss, 1.12), box_uv=True)
    for k in range(5):
        s = stream.child('stub', k)
        x = 0.2 + 0.32 * k
        y = 2.6 + 0.32 * k
        stamps.add('stone_grey', block_solid(0.85), (x, y, face - 0.12), scale=(0.07, 0.14, 0.17), rotation=turn, colour=_stone_colour(s, y, moss, 0.85), wobble=rng, wobble_amount=0.04, box_uv=True)


def _variant(name: str) -> Callable[[Frame], None]:
    """The builder of the bay ``name`` (a key of :data:`VARIANTS`)."""
    return partial(build_bay, variant=name)


BAY_VARIANTS: dict[str, Callable[[Frame], None]] = {'wall_bay_%s' % v: _variant(v) for v in VARIANTS}


def _quoins(stamps: Stamps, stream: Stream, rng: np.random.Generator, half_x: float, half_z: float, y1: float) -> None:
    """Long and short quoins up the four corners of a buttress, alternating which face the long side is on."""
    block = block_solid(0.97)
    y, row = 0.34, 0
    while y < y1 - 0.1:
        height = min(0.3 if row % 3 else 0.36, y1 - y)
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                s = stream.child('quoin', row, int(sx), int(sz))
                long_x = (row + (0 if sx * sz > 0 else 1)) % 2 == 0
                lx, lz = (0.62, 0.34) if long_x else (0.34, 0.62)
                cx, cz = sx * (half_x - lx / 2.0 + 0.01), sz * (half_z - lz / 2.0 + 0.01)
                stamps.add('stone_warm', block, (cx, y + 0.002, cz), scale=(lx / 2.0 - 0.008, height - 0.008, lz / 2.0 - 0.008), rotation=np.eye(3),
                           colour=_stone_colour(s, y, 0.1, 1.1), wobble=rng, wobble_amount=0.015, box_uv=True)
        y += height
        row += 1


def build_pier(frame: Frame) -> None:
    """A buttress of ashlar 1.4 m along the wall, 1.9 m across it and 4.0 m high, with a splayed foot, quoins up its corners and a sloped cap; the wall-walk runs over it."""
    detail = frame.detail
    hx, hz = PIER_ALONG / 2.0, PIER_ACROSS / 2.0
    stream = Stream(SEED, 'wall_pier')
    top = WALK - 0.03
    if detail >= 2:
        frame.box('stone_blocks', np.array([-hx, 0.0, -hz]), EYE, (PIER_ALONG, top, PIER_ACROSS), faces='xXzZ')
        return
    shaft = top - 0.65
    frame.box('stone_blocks', np.array([-hx, 0.3, -hz]), EYE, (PIER_ALONG, shaft - 0.3, PIER_ACROSS), faces='xXzZ', color=(0.92, 0.9, 0.86))
    obox(frame, 'stone_warm', (0.0, 0.18, 0.0), np.eye(3), (hx + 0.1, 0.18, hz + 0.1), bevel=0.05, grain=0, faces='xXyYzZ')
    frame.box('stone_blocks', np.array([-hx, shaft, -0.7]), EYE, (PIER_ALONG, 0.65, 1.4), faces='xXzZ', color=(0.92, 0.9, 0.86))
    # the buttress's top is a slope on each side of the wall's thickness: it sheds water off the wall's face
    for sign in (-1.0, 1.0):
        extrude(frame, 'stone_warm', [(sign * 0.7, top), (sign * hz, shaft), (sign * 0.7, shaft)], (-hx - 0.03, 0.0, 0.0), (0, 0, 1), (0, 1, 0), (PIER_ALONG + 0.06, 0, 0))
    if detail == 0:
        rng = noise(stream.child('shape'))
        with Stamps(frame) as stamps:
            _quoins(stamps, stream.child('quoins'), rng, hx, hz, shaft)
            for k in range(7):
                s = stream.child('tuft', k)
                angle = s.uniform(0.0, 6.28)
                stamps.cards('leaf_light', (math.cos(angle) * (hx + 0.2), 0.1, math.sin(angle) * (hz + 0.2)), s.uniform(0.25, 0.4), s.uniform(0.2, 0.3), yaw=s.uniform(0, 3), count=2,
                             colour=tone(s, 0.7, 1.0))


def build_collider(frame: Frame, merlons: str = 'fff') -> None:
    """The solid a walker meets in place of a bay: a box 4 m by 1.2 m under the wall-walk, the parapet's sill strip, and a box in each standing merlon.

    A stump counts as 0.35 m and a missing merlon as nothing; the boxes lie inside the visible stones so no wall shows where the walker is stopped.
    """
    frame.box('stone_rubble', np.array([-BAY / 2, 0.0, -0.6]), EYE, (BAY, WALK, 1.2), faces='xXzZ')
    frame.box('stone_rubble', np.array([-BAY / 2, WALK - 0.001, PARAPET_INNER + 0.02]), EYE, (BAY, SILL - WALK, PARAPET_OUTER - PARAPET_INNER - 0.04), faces='xXyYzZ')
    for k, state in enumerate(merlons):
        h = HEIGHT - SILL - 0.1 if state == 'f' else 0.3 if state == 's' else 0.0
        if h > 0:
            frame.box('stone_rubble', np.array([merlon_x(k) - MERLON / 2 + 0.02, SILL - 0.001, PARAPET_INNER + 0.02]), EYE,
                      (MERLON - 0.04, h, PARAPET_OUTER - PARAPET_INNER - 0.04), faces='xXyYzZ')

