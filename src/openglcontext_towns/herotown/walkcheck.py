"""Walking the hero town's hill with the engine's character controller.

:func:`hill_scene` writes the ground round the hill as a glTF file and :func:`walk_up` walks an avatar from the village up the causeway to
the tavern's forecourt; :func:`try_cliff` walks it at a cliff from below and reports where it stops. The physics is the engine's own, as in
``oglc-view``'s walk mode, so a slope the controller cannot climb stops the avatar here as it would stop a player.
"""
from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openglcontext_towns.herotown.layout import HeroLayout
from openglcontext_towns.herotown.site import GATE, PLATFORM_CENTRE, PLATFORM_HALF, WELL
from openglcontext_towns.herotown.town import HeroGeometry
from openglcontext_towns.tiles import Levels

__all__ = ['Walked', 'hill_scene', 'walk_up', 'try_cliff', 'CLIFFS']

#: The three cliffs: the point a walker starts from on the ground below and the point on the platform it walks toward.
CLIFFS = {'west': ((-PLATFORM_HALF[0] - 17.0, PLATFORM_CENTRE[1]), (0.0, PLATFORM_CENTRE[1])),
          'north': ((0.0, PLATFORM_CENTRE[1] - PLATFORM_HALF[1] - 17.0), (0.0, PLATFORM_CENTRE[1])),
          'east': ((PLATFORM_HALF[0] + 17.0, PLATFORM_CENTRE[1]), (0.0, PLATFORM_CENTRE[1]))}
#: How far the region written for the walk reaches, metres: the hill, the causeway and the lanes at its foot.
REGION = (-90.0, -110.0, 90.0, 175.0)


@dataclass(frozen=True)
class Walked:
    """The end of a walk: whether the avatar arrived, and where it stopped (x, y, z)."""

    arrived: bool
    reached: tuple[float, float, float]
    goal: tuple[float, float, float]


def hill_scene(geometry: HeroGeometry, directory: Path | None = None) -> Any:
    """The scenery round the hill as a loaded glTF scene (the faces, the causeway, the ground and the village's buildings and wall)."""
    from OpenGLContext.loaders.gltf.loader import load_gltf

    from openglcontext_towns.bake import SharedTextures, _write
    folder = Path(directory) if directory is not None else Path(tempfile.mkdtemp(prefix='herotown-walk-'))
    mesh = geometry.region(REGION, (0.0, 60.0), Levels(1.0e9, 1.0e9), ground=True, props=False, apron=False)
    textures = SharedTextures(geometry.library, folder / 'textures')
    target = folder / 'hill.glb'
    _write(mesh, [], textures, target)
    return load_gltf(str(target)).group


def _avatar(scene: Any, feet: tuple[float, float, float]) -> tuple[Any, Any]:
    from openglcontext_towns.townhouse.walkcheck import _Avatar, _Walker
    walker = _Walker(scene)
    return walker, _Avatar(walker, feet)


def walk_up(scene: Any, layout: HeroLayout, height: Any) -> Walked:
    """Walk from the road outside the gate, through the gate and the village, up the causeway and across the forecourt to the tavern's gate."""
    hill = layout.site.hill
    path = np.asarray(hill.causeway.points, dtype='f8')
    way: list[tuple[float, float]] = [(GATE[0], GATE[1] + 6.0), (GATE[0], GATE[1] - 8.0), (0.0, WELL[1] + 30.0), (0.0, WELL[1] + 12.0),
                                      (WELL[0] + 5.0, WELL[1] + 2.0), (WELL[0] + 4.0, WELL[1] - 6.0)]
    way += [(float(x), float(z)) for x, z in path[::-1]]
    gate = (0.0, PLATFORM_CENTRE[1] + PLATFORM_HALF[1] - 5.0)
    way.append(gate)
    start = (way[0][0], float(height(*way[0])) + 0.3, way[0][1])
    walker, avatar = _avatar(scene, start)
    try:
        ok = all(avatar.toward(x, z, 0.2) for x, z in way)
        here = avatar.position
    finally:
        walker.physics.close()
    goal = (gate[0], float(height(*gate)), gate[1])
    return Walked(ok and abs(here[1] - goal[1]) < 1.0 and math.hypot(here[0] - goal[0], here[2] - goal[2]) < 1.0, here, goal)


def try_cliff(scene: Any, layout: HeroLayout, height: Any, face: str) -> Walked:
    """Walk at the ``face`` cliff from the ground below, straight toward the platform; the avatar should stop at the foot."""
    (x0, z0), (x1, z1) = CLIFFS[face]
    start = (x0, float(height(x0, z0)) + 0.3, z0)
    walker, avatar = _avatar(scene, start)
    try:
        avatar.toward(x1, z1, 0.5)
        here = avatar.position
    finally:
        walker.physics.close()
    top = layout.site.top
    return Walked(here[1] > top - 1.0, here, (x1, top, z1))
