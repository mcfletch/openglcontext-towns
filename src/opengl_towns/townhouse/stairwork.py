"""The stair in timber, and the rails that keep a walker out of the stairwell.

:func:`build_stair` draws the flight that climbs from one storey to the next; :func:`build_balustrade` draws what guards
the opening in a floor. Both work from the :class:`~opengl_towns.townhouse.stairs.Stair` of a floor plan.
"""
from __future__ import annotations

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import bar
from opengl_towns.townhouse.floorplan import FloorPlan
from opengl_towns.townhouse.rect import Rect
from opengl_towns.townhouse.stairs import Stair

__all__ = ['build_stair', 'build_balustrade', 'exposed_sides', 'RAIL_HEIGHT']

#: The height of a rail above the floor or the step it guards.
RAIL_HEIGHT = 0.98
#: The distance between balusters.
BALUSTER = 0.14
#: How far in from the edge of the stair a rail stands.
INSET = 0.045
#: How far outside the treads the rail along an open side stands, so the whole width of a flight is the walker's.
OUTSET = 0.05
#: How far under a step's top the wood of the stair ends.
UNDER = 0.18


def exposed_sides(plan: FloorPlan, storey: int) -> set[str]:
    """The sides of the stair that no outside wall closes on a storey: ``v0``, ``v1`` (the sides of the flights) and ``end``."""
    stair = plan.stair
    assert stair is not None
    inner = plan.shell.storeys[storey].inner

    def walled(edge: Rect) -> bool:
        return (edge.depth < 0.01 and (edge.z0 - inner.z0 < 0.25 or inner.z1 - edge.z0 < 0.25)
                or edge.width < 0.01 and (edge.x0 - inner.x0 < 0.25 or inner.x1 - edge.x0 < 0.25))

    width, length = stair.shape.width, stair.length
    edges = {'v0': stair.rect_of(0.0, length, 0.0, 0.0), 'v1': stair.rect_of(0.0, length, width, width),
             'end': stair.rect_of(length, length, 0.0, width)}
    return {name for name, edge in edges.items() if not walled(edge)}


def _slab(frame: Frame, material: str, stair: Stair, u: tuple[float, float], v: tuple[float, float], y: tuple[float, float]) -> None:
    """A box of wood in the stair's coordinates, the grain running across the flight."""
    r = stair.rect_of(u[0], u[1], v[0], v[1])
    across = 2 if stair.heading in ('+x', '-x') else 0
    frame.box(material, (r.x0, y[0], r.z0), np.eye(3), (r.width, y[1] - y[0], r.depth), long_axis=across)


def _at(stair: Stair, u: float, v: float, y: float) -> np.ndarray:
    x, z = stair.point(u, v)
    return np.array([x, y, z])


def _post(frame: Frame, stair: Stair, u: float, v: float, y0: float, y1: float, thick: float = 0.09) -> None:
    """A newel post with a cap."""
    x, z = stair.point(u, v)
    half = thick / 2
    frame.box('oak_dark', (x - half, y0, z - half), np.eye(3), (thick, y1 - y0, thick), long_axis=1)
    frame.box('oak_mid', (x - half - 0.012, y1, z - half - 0.012), np.eye(3), (thick + 0.024, 0.03, thick + 0.024), long_axis=0)
    frame.box('oak_dark', (x - half * 0.6, y1 + 0.03, z - half * 0.6), np.eye(3), (thick * 0.6, 0.045, thick * 0.6), long_axis=1)


def _rail(frame: Frame, stair: Stair, a: tuple[float, float, float], b: tuple[float, float, float]) -> None:
    """A handrail on balusters between two points given as ``(u, v, height of the floor or step below)``."""
    pa, pb = _at(stair, *a[:2], a[2] + RAIL_HEIGHT), _at(stair, *b[:2], b[2] + RAIL_HEIGHT)
    run = float(np.hypot(pb[0] - pa[0], pb[2] - pa[2]))
    if run < 0.05:
        return
    bar(frame, 'oak_mid', pa, pb, 0.075, 0.06, bevel=0.015)
    count = max(1, int(run / BALUSTER))
    for k in range(count):
        t = (k + 0.5) / count
        top = pa + (pb - pa) * t
        foot = a[2] + (b[2] - a[2]) * t
        bar(frame, 'oak_dark', (top[0], foot - 0.02, top[2]), (top[0], top[1] - 0.02, top[2]), 0.032, 0.032,
            up=(1.0, 0.0, 0.0))


def build_stair(frame: Frame, plan: FloorPlan, storey: int) -> None:
    """The stair from ``storey`` to the one above: treads and risers, the landing, strings, rails and, on the ground, the
    panelling that closes in the space under it."""
    stair = plan.stair
    assert stair is not None
    shell = plan.shell
    y0 = shell.storeys[storey].floor
    rise = shell.storeys[storey + 1].floor - y0
    flights = stair.flights(rise)
    step = flights.step
    up, down = stair.lane('up'), stair.lane('down')
    nose = 0.03
    for t in flights.up:
        y = y0 + t.top
        _slab(frame, 'oak_mid', stair, (t.u0 - nose, t.u1 + 0.005), (t.v0, t.v1), (y - 0.045, y))
        _slab(frame, 'oak_dark', stair, (t.u0, t.u1), (t.v0 + 0.01, t.v1 - 0.01), (y - UNDER, y - 0.045))
        _slab(frame, 'oak_dark', stair, (t.u0, t.u0 + 0.03), (t.v0, t.v1), (y - step, y - 0.045))
    for t in flights.down:
        y = y0 + t.top
        _slab(frame, 'oak_mid', stair, (t.u0 - 0.005, t.u1 + nose), (t.v0, t.v1), (y - 0.045, y))
        _slab(frame, 'oak_dark', stair, (t.u0, t.u1), (t.v0 + 0.01, t.v1 - 0.01), (y - UNDER, y - 0.045))
        _slab(frame, 'oak_dark', stair, (t.u1 - 0.03, t.u1), (t.v0, t.v1), (y - step, y - 0.045))
    landing = y0 + flights.landing.top
    width, length, run = stair.shape.width, stair.length, stair.run
    _slab(frame, 'floor_worn', stair, (run, length), (0.0, width), (landing - 0.05, landing))
    _slab(frame, 'oak_dark', stair, (run + 0.01, length - 0.01), (0.01, width - 0.01), (landing - UNDER, landing - 0.05))
    # the risers onto the landing, off it and onto the floor above
    _slab(frame, 'oak_dark', stair, (run, run + 0.03), up, (landing - step, landing - 0.05))
    _slab(frame, 'oak_dark', stair, (flights.arrival - 0.03, flights.arrival), down, (y0 + rise - step, y0 + rise - 0.02))

    inner_up = up[1] if up[0] < down[0] else up[0]
    inner_down = down[0] if up[0] < down[0] else down[1]
    outer_up = up[0] if up[0] < down[0] else up[1]
    outer_down = down[1] if up[0] < down[0] else down[0]

    def toward_middle(v: float) -> float:
        return v + INSET if v < width / 2 else v - INSET

    def beyond(v: float) -> float:
        """The line outside the edge ``v`` of the stair, where the rail along an open side stands."""
        return v - OUTSET if v < width / 2 else v + OUTSET

    # strings: the sloping timbers the treads are housed in
    for v in (outer_up, inner_up):
        bar(frame, 'oak_dark', _at(stair, flights.start, toward_middle(v) if v == outer_up else v, y0 + step - 0.13),
            _at(stair, run, toward_middle(v) if v == outer_up else v, landing - 0.1), 0.06, 0.2)
    for v in (outer_down, inner_down):
        bar(frame, 'oak_dark', _at(stair, run, toward_middle(v) if v == outer_down else v, landing + step - 0.13),
            _at(stair, flights.arrival, toward_middle(v) if v == outer_down else v, y0 + rise - 0.1), 0.06, 0.2)

    # newels and rails: down the well between the flights, and up any side open to the room
    exposed = exposed_sides(plan, storey)
    side_of = {'up': 'v0' if outer_up < width / 2 else 'v1', 'down': 'v0' if outer_down < width / 2 else 'v1'}
    middle = width / 2
    _post(frame, stair, flights.start + 0.05, middle, y0, y0 + step + RAIL_HEIGHT + 0.08)
    _post(frame, stair, run - 0.02, middle, y0, y0 + rise + RAIL_HEIGHT + 0.08, 0.1)
    _rail(frame, stair, (flights.start + 0.05, middle, y0 + step), (run - 0.02, middle, landing))
    _rail(frame, stair, (run - 0.02, middle, landing), (flights.arrival + 0.05, middle, y0 + rise))
    if side_of['up'] in exposed:
        v = beyond(outer_up)
        _post(frame, stair, flights.start + 0.05, v, y0, y0 + step + RAIL_HEIGHT + 0.08)
        _post(frame, stair, run + 0.02, v, y0, landing + RAIL_HEIGHT + 0.08)
        _rail(frame, stair, (flights.start + 0.05, v, y0 + step), (run, v, landing))
        _rail(frame, stair, (run, v, landing), (length + OUTSET, v, landing))
    if side_of['down'] in exposed:
        v = beyond(outer_down)
        _post(frame, stair, flights.arrival + 0.05, v, y0 + rise - 0.3, y0 + rise + RAIL_HEIGHT + 0.08)
        _rail(frame, stair, (run, v, landing), (flights.arrival + 0.05, v, y0 + rise))
        _rail(frame, stair, (length + OUTSET, v, landing), (run, v, landing))
    if 'end' in exposed:
        low, high = beyond(0.0), beyond(width)
        _post(frame, stair, length + OUTSET, low, y0 if storey == 0 else landing - 0.2, landing + RAIL_HEIGHT + 0.08)
        _post(frame, stair, length + OUTSET, high, y0 if storey == 0 else landing - 0.2, landing + RAIL_HEIGHT + 0.08)
        _rail(frame, stair, (length + OUTSET, low, landing), (length + OUTSET, high, landing))
    if storey == 0:
        _panelling(frame, plan, exposed, side_of, rise)


def _panelling(frame: Frame, plan: FloorPlan, exposed: set[str], side_of: dict[str, str], rise: float) -> None:
    """Boards closing the space under the ground floor's stair: along its open sides and under the second flight's foot."""
    stair = plan.stair
    assert stair is not None
    floor = plan.shell.storeys[0].floor
    flights = stair.flights(rise)
    width, length = stair.shape.width, stair.length

    def upright(u: tuple[float, float], v: tuple[float, float], top: float) -> None:
        r = stair.rect_of(u[0], u[1], v[0], v[1])
        frame.box('oak_mid', (r.x0, floor, r.z0), np.eye(3), (r.width, top, r.depth), long_axis=1)

    def boards(u: tuple[float, float], v: tuple[float, float], top: float, along_u: bool) -> None:
        """Upright boards over a stretch of one side, a dark batten over each joint."""
        if top <= 0.04:
            return
        lo, hi = u if along_u else v
        count = max(1, round((hi - lo) / 0.25))
        for k in range(count):
            a, b = lo + (hi - lo) * k / count, lo + (hi - lo) * (k + 1) / count
            upright(*(((a, b), v) if along_u else (u, (a, b))), top)
            batten = (a - 0.012, a + 0.012) if k else (a, a + 0.024)
            proud_u, proud_v = ((batten, (v[0] - 0.008, v[1] + 0.008)) if along_u else ((u[0] - 0.008, u[1] + 0.008), batten))
            r = stair.rect_of(proud_u[0], proud_u[1], proud_v[0], proud_v[1])
            frame.box('oak_dark', (r.x0, floor, r.z0), np.eye(3), (r.width, top, r.depth), long_axis=1)

    for lane, treads in (('up', flights.up), ('down', flights.down)):
        side = side_of[lane]
        if side not in exposed:
            continue
        v = (0.01, 0.04) if side == 'v0' else (width - 0.04, width - 0.01)
        for t in treads:
            boards((t.u0, t.u1), v, t.top - UNDER, True)
        boards((flights.landing.u0, length), v, flights.landing.top - UNDER, True)
    if 'end' in exposed:
        boards((length - 0.04, length - 0.01), (0.04, width - 0.04), flights.landing.top - UNDER, False)
    # the end under the arriving flight, where a cupboard would be
    down = stair.lane('down')
    boards((flights.arrival + 0.02, flights.arrival + 0.05), down, rise - flights.step - UNDER, False)


def build_balustrade(frame: Frame, plan: FloorPlan, storey: int) -> None:
    """The rails round the stairwell on an upper floor.

    The side of the arriving flight and the far end are railed wherever no wall closes them. On the top floor, where no
    flight goes on up, so is the other side, the near end beside the head of the stair and the line between the two.
    """
    stair = plan.stair
    assert stair is not None and storey > 0
    floor = plan.shell.storeys[storey].floor
    top = storey == len(plan.shell.storeys) - 1
    exposed = exposed_sides(plan, storey)
    width, length = stair.shape.width, stair.length
    up, down = stair.lane('up'), stair.lane('down')
    up_side = 'v0' if up[0] < down[0] else 'v1'
    down_side = 'v1' if up_side == 'v0' else 'v0'
    # the rails stand on the floor just outside the stairwell, the treads of the arriving flight being open to the room
    v_of = {'v0': -OUTSET, 'v1': width + OUTSET}
    posts: set[tuple[float, float]] = set()

    def run(a: tuple[float, float], b: tuple[float, float]) -> None:
        _rail(frame, stair, (*a, floor), (*b, floor))
        posts.update((a, b))

    sides = [down_side] + ([up_side] if top else [])
    for side in sides:
        if side in exposed:
            run((-OUTSET, v_of[side]), (length / 2, v_of[side]))
            run((length / 2, v_of[side]), (length + OUTSET, v_of[side]))
    if 'end' in exposed:
        lo, hi = (v_of['v0'], v_of['v1']) if top else (v_of['v0'], down[1] - INSET) if down_side == 'v0' else (down[0] + INSET, v_of['v1'])
        run((length + OUTSET, lo), (length + OUTSET, hi))
    if top:
        middle = width / 2
        run((-OUTSET, v_of[up_side]), (-OUTSET, middle))
        run((-OUTSET, middle), (stair.run - 0.1, middle))
    for u, v in posts:
        _post(frame, stair, u, v, floor, floor + RAIL_HEIGHT + 0.08)
