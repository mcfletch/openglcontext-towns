"""Walking the baked gate lane with the engine's character controller, as ``oglc-view``'s walk mode does.

:func:`walk_lane` loads the tiles that can be stood on or walked into, makes their shapes the physics world's scenery and walks
an avatar along :func:`~openglcontext_towns.herotown.gatelane.layout.walk_route`, from inside the gate, past the well and up to
the stronghold.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.walkcheck import Walked

__all__ = ['walk_lane', 'walk_ways', 'WALKED_TILES', 'WAY_TILES', 'DOOR_REACH']

#: The tiles of the set a walker can reach.
WALKED_TILES = ('lane', 'behind', 'wall', 'land')


def walk_lane(out: Path, height: Callable[[float, float], float]) -> Walked:
    """Walk the route through the tile set in ``out``; ``height(x, z)`` is the land's, which the avatar is set down on."""
    from OpenGLContext.loaders.gltf.loader import load_gltf
    from OpenGLContext.scenegraph.basenodes import Group

    from openglcontext_towns.townhouse.walkcheck import _Avatar, _Walker
    scene = Group(children=[load_gltf(str(Path(out) / 'tiles' / (name + '.glb'))).group for name in WALKED_TILES])
    route = gl.walk_route()
    start, goal = route[0], route[-1]
    walker = _Walker(scene)
    try:
        avatar = _Avatar(walker, (start[0], height(*start) + 0.4, start[1]))
        arrived = all(avatar.toward(x, z, 0.3) for x, z in route[1:])
        here = avatar.position
    finally:
        walker.physics.close()
    end = (goal[0], height(*goal), goal[1])
    return Walked(arrived and abs(here[1] - end[1]) < 1.0 and math.hypot(here[0] - end[0], here[2] - end[2]) < 1.0, here, end)


#: How near a door's front the avatar must come, metres: the ground there climbs to the sill.
DOOR_REACH = 0.8
#: The tiles the ring lane and the doors are walked over.
WAY_TILES = ('lane', 'behind', 'wall', 'land', 'ring-east', 'ring-north', 'ring-west')


def walk_ways(out: Path, height: Callable[[float, float], float], seed: int = 7) -> dict[str, bool]:
    """Walk the ring lane end to end and from the lane to the front of each house's door; each way's name and whether the avatar arrived.

    A door is walked to from 4 m in front of it, where that is in the street, and arrived at within :data:`DOOR_REACH` of a point 1 m
    in front of it.
    """
    from OpenGLContext.loaders.gltf.loader import load_gltf
    from OpenGLContext.scenegraph.basenodes import Group

    from openglcontext_towns.townhouse.walkcheck import _Avatar, _Walker
    scene = Group(children=[load_gltf(str(Path(out) / 'tiles' / (name + '.glb'))).group for name in WAY_TILES])
    walker = _Walker(scene)
    found: dict[str, bool] = {}
    try:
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
    finally:
        walker.physics.close()
    return found
