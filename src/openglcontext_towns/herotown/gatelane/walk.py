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

__all__ = ['walk_lane', 'WALKED_TILES']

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
