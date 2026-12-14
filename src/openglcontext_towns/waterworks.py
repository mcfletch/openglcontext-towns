"""Water and what stands on it: the river's surface, stone bridges, and wharves with cranes and boats."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.gothic import facing
from openglcontext_towns.parts import beam, prism
from openglcontext_towns.props import barrel, crate
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['bridge', 'road_gaps', 'wharf', 'boat', 'crane', 'QUAY_STEP_RISE', 'QUAY_STEP_TREAD']

UP = np.array([0.0, 1.0, 0.0])


#: A bridge deck's slab, parapet and the arch geometry, metres.
DECK_SLAB = 0.55
PARAPET_HEIGHT = 0.9
PARAPET_THICKNESS = 0.45
ARCH_RISE = 0.3
PIER = 0.22
#: The rise and the tread of the steps from a bank down to a quay, metres.
QUAY_STEP_RISE = 0.19
QUAY_STEP_TREAD = 0.34
#: How far the middle of a bridge without houses stands above the line between its ends, as a fraction of its length, and its limit.
HUMP = 0.06
HUMP_LIMIT = 1.2


def road_gaps(a: np.ndarray, b: np.ndarray, half: float, roads: Sequence[tuple[float, np.ndarray]], margin: float = 0.3) -> list[tuple[float, float]]:
    """The stretches, in metres from ``a`` along a bridge to ``b``, where a road crosses one of its sides ``half`` either side of its axis.

    ``roads`` are each a half width and a centreline of (x, z). A road crossing at a slant takes a longer stretch of the side than
    one crossing square; overlapping stretches are one. A parapet or a house along the bridge leaves these clear.
    """
    along = np.asarray(b, dtype='f8') - np.asarray(a, dtype='f8')
    length = float(np.linalg.norm(along))
    if length < 1e-6:
        return []
    u = along / length
    side = np.array([u[1], -u[0]])
    found: list[tuple[float, float]] = []
    for road_half, line in roads:
        local = (np.asarray(line, dtype='f8') - np.asarray(a, dtype='f8')) @ np.stack([u, side]).T
        for (s0, t0), (s1, t1) in zip(local[:-1], local[1:]):
            for edge in (-half, half):
                if (t0 - edge) * (t1 - edge) >= 0.0 or t0 == t1:
                    continue
                crossing = s0 + (s1 - s0) * (edge - t0) / (t1 - t0)
                slant = abs(t1 - t0) / max(math.hypot(s1 - s0, t1 - t0), 1e-9)
                clear = road_half / max(slant, 0.35) + margin
                if -clear < crossing < length + clear:
                    found.append((float(crossing - clear), float(crossing + clear)))
    merged: list[tuple[float, float]] = []
    for lo, hi in sorted(found):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def bridge(frame: Frame, a: np.ndarray, b: np.ndarray, deck_a: float, deck_b: float, width: float, water: float,
           stream: Stream, *, houses: bool = False, roads: Sequence[tuple[float, np.ndarray]] = ()) -> None:
    """A stone bridge from ``a`` to ``b`` (x, z): solid arched side walls, a parapet and a cobbled deck.

    ``roads`` (a half width and a centreline each) are the roads that cross the bridge's sides near its ends, along the banks: the
    parapets and the houses leave them clear.

    ``deck_a`` and ``deck_b`` are the levels of the roadway at the two ends, where it meets the road. A bridge without houses
    arches up between them; one with houses (narrow timber houses along both sides of the roadway, their backs over the water) is
    level at the higher end. The arches are segmental, each a vault the width of the bridge, and the walls close at the ends.
    """
    along = np.array([b[0] - a[0], 0.0, b[1] - a[1]])
    length = float(np.linalg.norm(along))
    if length < 2.0:
        return
    u = along / length
    side = cross(UP, u)
    origin = np.array([a[0], 0.0, a[1]])
    half = width / 2
    if houses:
        deck_a = deck_b = max(deck_a, deck_b)
        hump = 0.0
    else:
        hump = min(HUMP_LIMIT, HUMP * length)

    def deck(s: float) -> float:
        return deck_a + (deck_b - deck_a) * s / length + hump * math.sin(math.pi * s / length)

    def at(s: float, t: float, y: float) -> np.ndarray:
        return origin + u * s + side * t + UP * y

    spans = max(1, round(length / 7.0))
    span = length / spans
    pier = PIER * span
    base = water - 1.0
    spring = water - 0.2
    arches = []
    for k in range(spans):
        s0, s1 = span * k + pier / 2, span * (k + 1) - pier / 2
        crown_limit = min(deck(s0), deck(s1), deck((s0 + s1) / 2)) - DECK_SLAB - 0.1 - spring
        rise = min((s1 - s0) * ARCH_RISE, max(crown_limit, 0.3))
        arches.append((s0, s1, rise))

    def intrados(arch: tuple[float, float, float], n: int = 10) -> list[tuple[float, float]]:
        s0, s1, rise = arch
        chord = s1 - s0
        radius = (chord * chord / 4 + rise * rise) / (2 * rise)
        centre_y = spring + rise - radius
        middle = (s0 + s1) / 2
        return [(s, centre_y + math.sqrt(max(radius * radius - (s - middle) ** 2, 0.0)))
                for s in (s0 + chord * i / n for i in range(n + 1))]

    def faces(points: list[np.ndarray], toward: np.ndarray, material: str, **keywords: object) -> None:
        facing(frame, material, points, toward, **keywords)

    def wall(sgn: int) -> None:
        """One side wall: pier faces from the base and the stone over each arch, closed at the top by the deck."""
        t = sgn * half
        outside = at(length / 2, sgn * (half + 5.0), deck(length / 2))
        cuts = [0.0] + [x for arch in arches for x in arch[:2]] + [length]
        for s0, s1 in zip(cuts[::2], cuts[1::2]):      # the stone between arches, from the base up
            steps = max(1, math.ceil((s1 - s0) / 1.2))
            for i in range(steps):
                sa, sb = s0 + (s1 - s0) * i / steps, s0 + (s1 - s0) * (i + 1) / steps
                faces([at(sa, t, base), at(sb, t, base), at(sb, t, deck(sb)), at(sa, t, deck(sa))], outside, 'stone_warm', cell=3.0,
                      u_axis=u, v_up=UP)
        for arch in arches:                                              # and over each arch, from its curve up
            curve = intrados(arch)
            for (sa, ya), (sb, yb) in zip(curve[:-1], curve[1:]):
                faces([at(sa, t, ya), at(sb, t, yb), at(sb, t, deck(sb)), at(sa, t, deck(sa))], outside, 'stone_warm', cell=3.0,
                      u_axis=u, v_up=UP)

    for sgn in (-1, 1):
        wall(sgn)
    for arch in arches:
        curve = intrados(arch)
        inside = at((arch[0] + arch[1]) / 2, 0.0, spring)
        for (sa, ya), (sb, yb) in zip(curve[:-1], curve[1:]):             # the vault the arch is
            faces([at(sa, -half, ya), at(sb, -half, yb), at(sb, half, yb), at(sa, half, ya)], inside, 'stone_blocks', cell=2.0)
        for s in arch[:2]:                                                # and the pier faces below its springing
            y = curve[0][1] if s == arch[0] else curve[-1][1]
            faces([at(s, -half, base), at(s, half, base), at(s, half, y), at(s, -half, y)], inside, 'stone_blocks', cell=2.0)
    outward = {0.0: -u, length: u}
    for s, direction in outward.items():                                   # the ends, closed where no bank hides them
        faces([at(s, -half, base), at(s, half, base), at(s, half, deck(s)), at(s, -half, deck(s))],
              at(s, 0.0, deck(s)) + direction, 'stone_warm', cell=3.0)
    steps = max(1, math.ceil(length / 1.5))
    marks = [length * i / steps for i in range(steps + 1)]
    for sa, sb in zip(marks[:-1], marks[1:]):                              # the roadway
        faces([at(sa, -half, deck(sa)), at(sb, -half, deck(sb)), at(sb, half, deck(sb)), at(sa, half, deck(sa))],
              at(sa, 0.0, deck(sa) + 5.0), 'cobble_warm', cell=3.0, u_axis=u, v_up=side)
    gaps = road_gaps(a, b, half, roads)
    for sgn in (-1, 1):                                                    # and the parapets along its edges, open where a road crosses
        for sa, sb in zip(marks[:-1], marks[1:]):
            if any(lo < (sa + sb) / 2 < hi for lo, hi in gaps):
                continue
            centre = sgn * (half - PARAPET_THICKNESS / 2)
            beam(frame, 'stone_blocks', at(sa, centre, deck(sa) + PARAPET_HEIGHT / 2), at(sb, centre, deck(sb) + PARAPET_HEIGHT / 2),
                 PARAPET_THICKNESS, PARAPET_HEIGHT, UP, extend=0.02)
    if houses:
        bridge_houses(frame, a, b, deck_a + 0.02, width, stream, gaps=gaps)


def bridge_houses(frame: Frame, a: np.ndarray, b: np.ndarray, deck: float, width: float, stream: Stream,
                  roadway: float = 5.0, gaps: Sequence[tuple[float, float]] = ()) -> None:
    """Two rows of narrow houses along a bridge, gables to the roadway, with a clear stretch at each end and across each of ``gaps``."""
    from openglcontext_towns.house import HouseSpec, build_house
    along = np.array([b[0] - a[0], b[1] - a[1]])
    length = float(np.linalg.norm(along))
    if length < 20.0:
        return
    u = along / length
    side = np.array([-u[1], u[0]])
    plasters = ('plaster_cream', 'plaster_white', 'plaster_ochre', 'plaster_pink', 'plaster_grey')
    for sgn in (-1, 1):
        face = -side * sgn                      # the way the fronts look: toward the roadway
        yaw = math.atan2(face[0], face[1])
        x_axis = np.array([math.cos(yaw), -math.sin(yaw)])
        t, k = 3.0, 0
        while t < length - 3.0:
            s = stream.child('bh', sgn, k)
            w = s.uniform(3.4, 5.0)
            if t + w > length - 3.0:
                break
            blocked = next((hi for lo, hi in gaps if t < hi and t + w > lo), None)
            if blocked is not None:
                t = blocked + 0.7                                    # the eaves reach half a metre beyond a house
                continue
            depth = s.uniform(3.6, 4.6)
            floors = s.integer(2, 4)
            spec = HouseSpec(width=w, depth=depth, storeys=(2.5, 2.3, 2.2)[:floors], jetty=(0.0, 0.45, 0.3)[:floors],
                             ridge_axis='z', pitch=52.0, plaster=s.choice(plasters), roof=s.choice(('roof_tile_red', 'roof_tile_brown')),
                             style=('panel', 'panel', 'close')[:floors], shutters=None, window_boxes=0.0, chimney='ridge', dormers=0,
                             ground='plaster', facade='timber', rear=False, plinth=0.0)
            centre = a + u * (t + w / 2)
            origin = centre + side * sgn * roadway / 2 - x_axis * w / 2
            f = Frame(frame.mesh, (float(origin[0]), deck, float(origin[1])), yaw, frame.weathering, detail=frame.detail)
            with f.active() if f.weathering is not None else _null():
                build_house(f, spec, s.child('house'))
            t += w + s.uniform(0.15, 0.9)
            k += 1


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def crane(frame: Frame, x: float, y: float, z: float, yaw: float) -> None:
    """A treadwheel harbour crane: a timber tower, a jib and a great wheel."""
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    base = np.array([x, y, z])
    for sx in (-1, 1):
        for sz in (-1, 1):
            p = base + u * sx * 1.1 + n * sz * 1.1
            beam(frame, 'oak_dark', p, base + UP * 6.0 + u * sx * 0.35 + n * sz * 0.35, 0.28, 0.28, n)
    for h in (1.5, 3.2, 4.8):
        for sx, sz, ex, ez in ((-1, -1, 1, -1), (1, -1, 1, 1), (1, 1, -1, 1), (-1, 1, -1, -1)):
            k = 1.0 - h / 6.5 * 0.7
            beam(frame, 'oak_dark', base + UP * h + u * sx * 1.1 * k + n * sz * 1.1 * k, base + UP * h + u * ex * 1.1 * k + n * ez * 1.1 * k, 0.16, 0.16, UP)
    beam(frame, 'oak_dark', base + UP * 5.6 - n * 1.0, base + UP * 7.6 + n * 4.2, 0.3, 0.3, u)
    beam(frame, 'iron', base + UP * 7.4 + n * 4.0, base + UP * 4.2 + n * 4.0, 0.03, 0.03, u)
    frame.box('oak_mid', base + UP * 4.0 + n * 3.9 - u * 0.2, np.stack([u, UP, n]), (0.4, 0.4, 0.4))
    # the wheel, a ring of spokes and a tread
    for k in range(10):
        a = 2 * math.pi * k / 10
        beam(frame, 'oak_dark', base + UP * 3.4 + n * (-0.3), base + UP * (3.4 + 2.2 * math.sin(a)) + n * (-0.3 + 2.2 * math.cos(a)) + u * 1.3, 0.14, 0.14, u)
        beam(frame, 'oak_dark', base + UP * 3.4 + n * (-0.3) - u * 1.3, base + UP * (3.4 + 2.2 * math.sin(a)) + n * (-0.3 + 2.2 * math.cos(a)) - u * 1.3, 0.14, 0.14, u)
    axle = base + UP * 3.4 - n * 0.3
    for k in range(18):
        a0, a1 = 2 * math.pi * k / 18, 2 * math.pi * (k + 1) / 18
        rim0, rim1 = (UP * math.sin(a) + n * math.cos(a) for a in (a0, a1))
        for off in (-1.3, 1.3):
            beam(frame, 'oak_mid', axle + rim0 * 2.3 + u * off, axle + rim1 * 2.3 + u * off, 0.16, 0.16, u)
        tread = [axle + rim0 * 2.3 - u * 1.3, axle + rim1 * 2.3 - u * 1.3, axle + rim1 * 2.3 + u * 1.3, axle + rim0 * 2.3 + u * 1.3]
        middle = sum(tread) / 4
        facing(frame, 'oak_mid', tread, middle + (middle - axle), cell=3.0)       # the planked tread, seen from outside
        facing(frame, 'oak_mid', tread, axle + (middle - axle) * 0.5, cell=3.0)   # and from inside the drum, where the treaders walk
    crate(frame, tuple(base + n * 3.55 + UP * 3.25 - u * 0.35), (0.7, 0.7, 0.7))      # the load, hung from the block


#: A boat's hull: stations along it, planking rows from the keel to the gunwale, and how thick the planking is, metres.
HULL_STATIONS, HULL_STRAKES, PLANK = 13, 3, 0.05


def _hull_width(t: float) -> float:
    """Half the beam at the fraction ``t`` of the hull's length; the stem and stern are points."""
    return 1.1 * math.sin(math.pi * t) ** 0.7


def _hull_lift(t: float) -> float:
    """How far the keel line rises toward the stem and stern."""
    return 0.45 * abs(2.0 * t - 1.0) ** 2.2


def _hull_point(t: float, f: float, inner: bool = False) -> tuple[float, float]:
    """(across, up) of the hull at ``t`` along it and ``f`` of the way from the keel (0) to the gunwale (1); the inner skin is a plank thick inside the outer."""
    across = _hull_width(t) * f ** 0.7
    up = -0.25 + 0.65 * f + _hull_lift(t)
    return (max(across - PLANK, 0.0), up + PLANK) if inner else (across, up)


def _hull_across(t: float, up: float, inner: bool = False) -> float:
    """The half width of the hull at height ``up`` above the waterline reference, at ``t`` along it."""
    f = min(max((up - _hull_lift(t) + 0.25 - (PLANK if inner else 0.0)) / 0.65, 0.0), 1.0)
    return _hull_point(t, f, inner)[0]


def boat(frame: Frame, x: float, y: float, z: float, yaw: float, stream: Stream, *, length: float = 6.0) -> None:
    """A clinker-built boat: a closed hull of overlapping strakes planked inside and out, a gunwale, thwarts, a floor, and perhaps a stack of cargo."""
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    base = np.array([x, y, z])
    inside = base + UP * 0.1

    def at(t: float, side: int, f: float, inner: bool = False) -> np.ndarray:
        across, up = _hull_point(t, f, inner)
        return base + u * (t - 0.5) * length + n * side * across + UP * up

    ts = [k / (HULL_STATIONS - 1) for k in range(HULL_STATIONS)]
    for t0, t1 in zip(ts, ts[1:]):
        for side in (-1, 1):
            for strake in range(HULL_STRAKES):
                f0, f1 = strake / HULL_STRAKES, (strake + 1) / HULL_STRAKES
                outer = [at(t0, side, f0), at(t1, side, f0), at(t1, side, f1), at(t0, side, f1)]
                middle = sum(outer) / 4
                facing(frame, 'oak_weathered', outer, middle + (middle - inside), cell=3.0)
                liner = [at(t0, side, f0, True), at(t1, side, f0, True), at(t1, side, f1, True), at(t0, side, f1, True)]
                facing(frame, 'oak_weathered', liner, inside, cell=3.0)
            cap = [at(t0, side, 1.0), at(t1, side, 1.0), at(t1, side, 1.0, True), at(t0, side, 1.0, True)]
            facing(frame, 'oak_weathered', cap, sum(cap) / 4 + UP, cell=3.0)
    for frac in (-0.25, 0.0, 0.25):
        t = 0.5 + frac
        half = max(_hull_across(t, 0.35, True) - 0.03, 0.2)
        beam(frame, 'oak_dark', base + u * frac * length - n * half + UP * 0.35, base + u * frac * length + n * half + UP * 0.35, 0.22, 0.05, UP)
    floor = [t for t in ts if 0.12 <= t <= 0.88]
    for t0, t1 in zip(floor, floor[1:]):
        y0, y1 = (max(0.12, _hull_point(t, 0.0, True)[1] + 0.02) for t in (t0, t1))
        h0, h1 = (0.9 * _hull_across(t, y, True) for t, y in ((t0, y0), (t1, y1)))
        quad = [base + u * (t0 - 0.5) * length - n * h0 + UP * y0, base + u * (t1 - 0.5) * length - n * h1 + UP * y1,
                base + u * (t1 - 0.5) * length + n * h1 + UP * y1, base + u * (t0 - 0.5) * length + n * h0 + UP * y0]
        facing(frame, 'oak_dark', quad, sum(quad) / 4 + UP, cell=3.0)
    if stream.chance(0.6):
        for k in range(3):
            barrel(frame, tuple(base + u * (k - 1) * 0.9 + UP * 0.1), 0.3, 0.75)


def barge(frame: Frame, x: float, y: float, z: float, yaw: float, stream: Stream, *, length: float = 16.0) -> None:
    """A river barge: a long clinker hull with a deckhouse, a mast and a square linen sail."""
    boat(frame, x, y, z, yaw, stream, length=length)
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    base = np.array([x, y, z])
    mast_at = base + u * length * 0.12
    height = length * 0.8
    beam(frame, 'oak_dark', mast_at, mast_at + UP * height, 0.16, 0.16, n)
    yard = mast_at + UP * height * 0.88
    beam(frame, 'oak_dark', yard - n * length * 0.22, yard + n * length * 0.22, 0.1, 0.1, UP)
    corners = [yard - n * length * 0.22, yard + n * length * 0.22, mast_at + n * length * 0.2 + UP * height * 0.3,
               mast_at - n * length * 0.2 + UP * height * 0.3]
    for order in (corners, corners[::-1]):
        frame.quad('sail', *[tuple(p) for p in order], cell=3.0)
    cabin = base - u * length * 0.28
    frame.box('oak_mid', cabin - n * 0.8 + UP * 0.2, np.stack([u, UP, n]), (length * 0.18, 1.3, 1.6), cell=3.0)
    frame.box('roof_planks', cabin - n * 0.9 + UP * 1.5 - u * 0.1, np.stack([u, UP, n]), (length * 0.18 + 0.2, 0.12, 1.8), cell=3.0)


def _quay_steps(frame: Frame, landing: np.ndarray, along: np.ndarray, out: np.ndarray, top: float, deck: float, width: float = 1.6) -> None:
    """Stone steps from ``top`` down to a quay's ``deck`` at ``landing`` (the point on the deck's landward edge), climbing away from the water."""
    count = max(2, math.ceil((top - deck) / QUAY_STEP_RISE))
    rise = (top - deck) / count
    axes = np.stack([along, UP, out])
    for k in range(count - 1):                          # the last riser is the deck's own edge
        distance = (count - 1 - k) * QUAY_STEP_TREAD
        corner = landing - out * distance - along * width / 2
        height = top - (k + 1) * rise
        frame.box('stone_step', np.array([corner[0], deck - 0.1, corner[2]]), axes, (width, height - deck + 0.1, QUAY_STEP_TREAD), cell=1.0)


def wharf(frame: Frame, shore: np.ndarray, out: np.ndarray, y_deck: float, water: float, stream: Stream, *,
          length: float = 18.0, reach: float = 3.4, crane_at: float | None = 0.5, bank: float | None = None) -> None:
    """A timber quay along the bank at ``shore`` (x, z), reaching ``out`` (a unit vector over the water).

    ``bank`` is the height of the ground behind the quay; where it stands above the deck a flight of stone steps leads down from it to
    the middle of the quay's landward edge.
    """
    out3 = np.array([out[0], 0.0, out[1]])
    along = cross(UP, out3)
    base = np.array([shore[0], y_deck, shore[1]]) - along * length / 2
    axes = np.stack([along, UP, out3])      # along x up = out, so the box runs from the bank over the water
    frame.box('oak_mid', base - UP * 0.12, axes, (length, 0.12, reach), long_axis=2, cell=4.0)
    for k in range(int(length / 2.2) + 1):
        for r in (0.3, reach - 0.3):
            p = base + along * k * 2.2 + out3 * r
            beam(frame, 'oak_dark', np.array([p[0], water - 1.5, p[2]]), np.array([p[0], y_deck + 0.8, p[2]]), 0.3, 0.3, along)
    beam(frame, 'oak_dark', base + out3 * (reach - 0.15) + UP * 0.1, base + along * length + out3 * (reach - 0.15) + UP * 0.1, 0.25, 0.25, UP)
    beam(frame, 'oak_dark', base + out3 * 0.3 + UP * 0.4, base + along * length + out3 * 0.3 + UP * 0.4, 0.3, 0.3, UP)
    for k in range(0, int(length / 3.0) + 1):
        p = base + along * k * 3.0 + out3 * (reach - 0.3)
        prism(frame, 'oak_dark', (p[0], y_deck, p[2]), 0.14, 0.85, sides=6)
    if bank is not None and bank - y_deck > 0.3:
        _quay_steps(frame, np.array([shore[0], y_deck, shore[1]]), along, out3, bank, y_deck)
    if crane_at is not None:
        p = base + along * length * crane_at + out3 * (reach * 0.5)
        crane(frame, p[0], y_deck, p[2], math.atan2(out3[0], out3[2]) + math.pi / 2)
    for k in range(3):
        s = stream.child('stack', k)
        p = base + along * s.uniform(0.1, 0.9) * length + out3 * s.uniform(0.6, reach - 0.8)
        if s.chance(0.5):
            barrel(frame, (p[0], y_deck, p[2]), 0.32, 0.85)
        else:
            crate(frame, (p[0], y_deck, p[2]), (0.7, 0.6, 0.6))
