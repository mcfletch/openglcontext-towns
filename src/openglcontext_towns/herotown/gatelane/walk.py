"""Walking the baked gate lane with the engine's character controller, as ``oglc-view``'s walk mode does.

The tiles that can be stood on or walked into are loaded and their shapes made the physics world's scenery. :func:`walk_road`
walks the main road from outside the gate to the tavern's door and back, :func:`walk_network` every side street and opening both
ways, :func:`walk_imperial` the imperial road from inside the gate to deep in the forest and back, and :func:`walk_ways` the lane
round the hill and the way to each door in the street.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from openglcontext_towns.cliffs import CliffHill
from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.gatelane import ways as gw
from openglcontext_towns.herotown.walkcheck import Walked

__all__ = ['walk_road', 'walk_network', 'walk_imperial', 'walk_ways', 'WALKED_TILES', 'DOOR_REACH', 'DEEP']

#: The tiles of the set a walker can reach; the tavern's is left out of a set built without it.
WALKED_TILES = ('lane', 'behind', 'wall', 'land', 'forest', 'road', 'deep-road', 'ring-east', 'ring-north', 'ring-west', 'tavern')
#: How far past the forest's edge the imperial road is walked, metres.
DEEP = 150.0
#: How near a door's front the avatar must come, metres: the ground there climbs to the sill.
DOOR_REACH = 0.8


@contextmanager
def _walking(out: Path) -> Iterator[Any]:
    """A walker over the tile set in ``out``."""
    from OpenGLContext.loaders.gltf.loader import load_gltf
    from OpenGLContext.scenegraph.basenodes import Group

    from openglcontext_towns.townhouse.walkcheck import _Walker
    tiles = [Path(out) / 'tiles' / (name + '.glb') for name in WALKED_TILES]
    walker = _Walker(Group(children=[load_gltf(str(tile)).group for tile in tiles if tile.exists()]))
    try:
        yield walker
    finally:
        walker.physics.close()


def _follow(walker: Any, hill: CliffHill, way: gw.Way, points: Sequence[Sequence[float]], avatar: Any = None) -> Walked:
    """Walk along ``points`` of ``way``; where the avatar ended and whether that is the last of them. An ``avatar`` already standing
    at the first point walks on; otherwise one is set down there."""
    from openglcontext_towns.townhouse.walkcheck import _Avatar
    route = [(float(x), float(z)) for x, z in points]
    start, goal = route[0], route[-1]
    avatar = avatar or _Avatar(walker, (start[0], gl.way_floor(hill, way, *start) + 0.4, start[1]))
    arrived = all(avatar.toward(x, z, 0.25) for x, z in route[1:])
    here = avatar.position
    end = (goal[0], gl.way_floor(hill, way, *goal), goal[1])
    return Walked(arrived and abs(here[1] - end[1]) < 0.8 and math.hypot(here[0] - end[0], here[2] - end[2]) < 1.0, here, end)


def walk_road(out: Path, hill: CliffHill) -> tuple[Walked, Walked]:
    """Walk the main road up from outside the gate to the tavern's door, and back down it."""
    from openglcontext_towns.townhouse.walkcheck import _Avatar
    road = gl.road()
    points = [*road.points.tolist(), (0.0, gl.DOOR_INSIDE)]       # on through the open door
    with _walking(out) as walker:
        start = points[0]
        avatar = _Avatar(walker, (start[0], gl.way_floor(hill, road, *start) + 0.4, start[1]))
        return _follow(walker, hill, road, points, avatar), _follow(walker, hill, road, points[::-1], avatar)


def walk_network(out: Path, hill: CliffHill) -> dict[str, Walked]:
    """Walk every side street and every opening off the road, each there (``<name>``) and back (``<name> back``)."""
    found: dict[str, Walked] = {}
    with _walking(out) as walker:
        for way in gl.plan_gatelane().ways:
            if way.kind in ('street', 'opening'):
                found[way.id] = _follow(walker, hill, way, way.points)
                found[way.id + ' back'] = _follow(walker, hill, way, way.points[::-1])
    return found


def walk_imperial(out: Path, hill: CliffHill, seed: int = 7, side: float = 0.0) -> tuple[Walked, Walked]:
    """Walk the imperial road from inside the gate to :data:`DEEP` metres into the forest, and back, ``side`` metres from its
    middle outside the gate."""
    from openglcontext_towns.herotown.gatelane.outland import Outland
    from openglcontext_towns.townhouse.walkcheck import _Avatar
    road = Outland(hill, seed).road
    start, end = gl.GATE_Z - 6.0, road.forest + DEEP
    out_points = [(0.0, start), (0.0, gl.GATE_Z + 4.0), *((side, float(z)) for z in np.arange(gl.GATE_Z + 10.0, end, 8.0)),
                  (side, end)]

    def follow(walker: Any, avatar: Any, points: Sequence[tuple[float, float]]) -> Walked:
        arrived = all(avatar.toward(x, z, 0.3) for x, z in points[1:])
        here = avatar.position
        x, z = points[-1]
        floor = float(road.surface(np.array(x), np.array(z)))
        return Walked(arrived and abs(here[1] - floor) < 0.8 and math.hypot(here[0] - x, here[2] - z) < 1.0, here, (x, floor, z))

    with _walking(out) as walker:
        avatar = _Avatar(walker, (0.0, float(road.surface(np.array(0.0), np.array(start))) + 0.4, start))
        return follow(walker, avatar, out_points), follow(walker, avatar, out_points[::-1])


def walk_ways(out: Path, height: Callable[[float, float], float], seed: int = 7) -> dict[str, bool]:
    """Walk the ring lane end to end and from the lane to the front of each house's door; each way's name and whether the avatar arrived.

    A door is walked to from 4 m in front of it, where that is in the street, and arrived at within :data:`DOOR_REACH` of a point 1 m
    in front of it.
    """
    from openglcontext_towns.townhouse.walkcheck import _Avatar
    found: dict[str, bool] = {}
    with _walking(out) as walker:
        ring = [(float(x), float(z)) for x, z in gl.RING_WAY]
        avatar = _Avatar(walker, (ring[0][0], height(*ring[0]) + 0.4, ring[0][1]))
        found['ring'] = all(avatar.toward(x, z, 0.3) for x, z in ring[1:])
        for house in gl.plan_gatelane(seed).houses:
            lo, hi = gl.door_span(house)
            middle = (lo + hi) / 2.0
            start, goal = (float(v) for v in house.front_point(middle, 4.0)), (float(v) for v in house.front_point(middle, 1.0))
            start, goal = tuple(start), tuple(goal)
            if not gl.in_street(*start):
                continue
            avatar = _Avatar(walker, (start[0], height(*start) + 0.4, start[1]))
            avatar.toward(*goal, 0.3)
            here = avatar.position
            found['door ' + house.id] = math.hypot(here[0] - goal[0], here[2] - goal[1]) < DOOR_REACH
    return found
