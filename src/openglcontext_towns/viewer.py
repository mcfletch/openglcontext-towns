"""``oglc-town view``: walk a town streamed through the engine."""
from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
from OpenGLContext import renderoptions, testingcontext
from OpenGLContext.move.followcam import look_at_orientation
from OpenGLContext.scenegraph.background import Background
from OpenGLContext.scenegraph.light import DirectionalLight
from OpenGLContext.scenegraph.scenegraph import SceneGraph

from openglcontext_towns.moods import MOODS
from openglcontext_towns.streaming import TownTiles

__all__ = ['view_town']

DEFAULTS = {'OPENGLCONTEXT_RENDERER': 'pbr', 'OPENGLCONTEXT_IBL': 'off', 'OPENGLCONTEXT_BACKEND': 'glfw'}


class TownViewer:
    """The viewer: a sky, a sun and the town's tiles, streamed to wherever the camera is.

    ``tiles`` and ``start`` are set on the class by :func:`view_town` before the context is made.
    """

    tiles: TownTiles
    mood: str = 'day'
    reach: float = 220.0
    start: tuple[float, float, float] = (0.0, 2.0, 40.0)
    #: Where the camera looks at the start, or None to look the way the platform does.
    target: tuple[float, float, float] | None = None
    #: Metres the camera walks toward ``target`` each frame, so a bounded run crosses tiles as they stream in.
    tour: float = 0.0
    #: Whether grass and small flowers are drawn over open ground, from the forest demo's baked cover.
    grass: bool = True
    #: Whether the camera walks on the ground and is stopped by buildings (the engine's terrain walker) or flies.
    walk: bool = True
    #: Edits (:class:`openglcontext_towns.story.Edit`) told to the town one each ``story_every`` seconds while the window is open, or None.
    story: list[Any] | None = None
    story_every: float = 20.0
    eye_height = 1.7
    cover: Any = None
    platform: Any
    renderingForCapture: bool
    getViewPort: Callable[[], tuple[int, int]]
    triggerRedraw: Any

    def OnInit(self) -> None:  # pragma: no cover - needs a window
        from OpenGLContext.scenegraph.generatedtiles import GeneratedTiles
        self.streamed = GeneratedTiles(self.tiles, reach=self.reach, fovy=math.radians(50.0), workers=2,
                                       memory_budget=1024 * 1024 * 1024)
        mood = MOODS.get(self.mood, MOODS['day'])
        from OpenGLContext.scenegraph.fog import Fog
        children: list[Any] = [
            Background(skyColor=mood['sky'], skyAngle=[1.2, 1.5708], groundColor=mood['ground'], groundAngle=[1.5708]),
            DirectionalLight(direction=mood['direction'], intensity=mood['intensity'], color=mood['light']),
            self.streamed,
        ]
        from openglcontext_towns.cover import grass_cover
        self.cover = grass_cover(self.tiles.geometry) if self.grass else None
        if self.cover is not None:
            children.append(self.cover)
        if mood['fog'] is not None:
            children.insert(0, Fog(color=mood['fog'][0], fogType='EXPONENTIAL', visibilityRange=mood['fog'][1]))
        self.gltf_scene_ambient = mood['ambient']
        self.sg = SceneGraph(children=children)
        self.platform.setPosition(self.start)
        if self.target is not None:
            self.platform.setOrientation(look_at_orientation(self.start, self.target))
        if self.walk:
            from openglcontext_towns.cover import TownGround
            from openglcontext_towns.walk import building_colliders
            positions, radii = building_colliders(self.tiles.geometry.town)
            self.init_walk(TownGround(self.tiles.geometry), collider_pos=positions, collider_radius=radii)  # type: ignore[attr-defined]
            self.setupPhysics(enable=True)  # type: ignore[attr-defined]
            self.standAvatarOnTerrain((self.start[0], self.start[2]))  # type: ignore[attr-defined]
        if self.renderingForCapture:
            # a bounded run draws its frames at once, so make the first view's tiles before it starts
            for _ in range(12):
                self.streamed.prime(self.start, 700, timeout=120.0)
            drawn = len(self.streamed.children)
            wanted = len(self.streamed.tileset.root.children)
            print('streamed %d of %d tiles' % (drawn, wanted), flush=True)

    def _tell(self) -> None:  # pragma: no cover - needs a window
        """Tell the next edit of the story to the town when its time comes: the tiles it touches are made again and the rest stay."""
        import time

        from openglcontext_towns.story import TownState, tell
        now = time.monotonic()
        if not self.story:
            return
        if not hasattr(self, '_told'):
            self._told, self._state = now, TownState(self.tiles.geometry.town.plan)
        if now - self._told < self.story_every:
            return
        self._told = now
        edit = self.story.pop(0)
        self._state = tell(self._state, edit, self.tiles, self.streamed)
        print('%s %s' % (edit.kind, edit.target), flush=True)
        self.triggerRedraw(1)

    def _walk(self) -> None:  # pragma: no cover - needs a window
        """Step the camera ``tour`` metres toward the target, level."""
        here = np.array(self.platform.position[:3], dtype='f8')
        there = np.array(self.target, dtype='f8')
        step = there - here
        step[1] = 0.0
        distance = float(np.linalg.norm(step))
        if distance > self.tour:
            self.platform.setPosition(tuple(here + step / distance * self.tour))

    def Render(self, mode: Any = 0) -> Any:  # pragma: no cover - needs a window
        if self.tour and self.target is not None:
            self._walk()
        self._tell()
        self.streamed.update_for_camera(tuple(self.platform.position[:3]), self.getViewPort()[1] or 700)
        if self.cover is not None:
            self.cover.update(tuple(self.platform.position[:3]))
        result = super().Render(mode)  # type: ignore[misc]  # the interactive context's own Render
        if self.streamed.runtime.pending_uploads or not self.streamed.children or self.story:
            self.triggerRedraw(1)                  # a story keeps time by the frames, so a still window still draws them
        return result


@functools.cache
def viewer_context(walk: bool = True) -> Any:
    """The viewer over whichever interactive context the environment names, walking the ground or flying."""
    base: Any = testingcontext.getInteractive()
    if walk:
        from OpenGLContext.move.terrainwalk import TerrainWalkMixin

        class WalkingContext(TownViewer, TerrainWalkMixin, base):
            pass

        return WalkingContext

    class FlyingContext(TownViewer, base):
        pass

    return FlyingContext


def view_town(tiles: TownTiles, *, start: tuple[float, float, float], reach: float, size: tuple[int, int] | None = None,
              target: tuple[float, float, float] | None = None, tour: float = 0.0, mood: str = 'day', walk: bool = True,
              grass: bool = True, story: list[Any] | None = None, story_every: float = 20.0) -> Any:
    """Open a window on the town and run until it is closed. ``story`` is a list of edits told to the town one each ``story_every`` seconds."""
    for name, value in DEFAULTS.items():
        renderoptions.default_env(name, value)
    context = viewer_context(walk)
    context.tiles, context.start, context.reach = tiles, start, reach
    context.target, context.tour, context.mood = target, tour, mood
    context.walk, context.grass = walk, grass
    context.story, context.story_every = story, story_every
    return context.ContextMainLoop(size=size) if size else context.ContextMainLoop()
