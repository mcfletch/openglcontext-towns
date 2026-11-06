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

from opengl_towns.streaming import TownTiles

__all__ = ['view_town']

DEFAULTS = {'OPENGLCONTEXT_RENDERER': 'pbr', 'OPENGLCONTEXT_IBL': 'off', 'OPENGLCONTEXT_BACKEND': 'glfw'}


class TownViewer:
    """The viewer: a sky, a sun and the town's tiles, streamed to wherever the camera is.

    ``tiles`` and ``start`` are set on the class by :func:`view_town` before the context is made.
    """

    tiles: TownTiles
    reach: float = 220.0
    start: tuple[float, float, float] = (0.0, 2.0, 40.0)
    #: Where the camera looks at the start, or None to look the way the platform does.
    target: tuple[float, float, float] | None = None
    #: Metres the camera walks toward ``target`` each frame, so a bounded run crosses tiles as they stream in.
    tour: float = 0.0
    platform: Any
    renderingForCapture: bool
    getViewPort: Callable[[], tuple[int, int]]
    triggerRedraw: Callable[[int], None]

    def OnInit(self) -> None:  # pragma: no cover - needs a window
        from OpenGLContext.scenegraph.generatedtiles import GeneratedTiles
        self.gltf_scene_ambient = 0.3
        self.streamed = GeneratedTiles(self.tiles, reach=self.reach, fovy=math.radians(50.0), workers=2,
                                       memory_budget=1024 * 1024 * 1024)
        self.sg = SceneGraph(children=[
            Background(skyColor=[[0.24, 0.44, 0.78], [0.52, 0.70, 0.94], [0.82, 0.90, 0.98]], skyAngle=[1.2, 1.5708],
                       groundColor=[[0.40, 0.44, 0.36], [0.55, 0.55, 0.48]], groundAngle=[1.5708]),
            DirectionalLight(direction=(-0.45, -0.8, -0.4), intensity=1.25, color=(1.0, 0.95, 0.82)),
            self.streamed,
        ])
        self.platform.setPosition(self.start)
        if self.target is not None:
            self.platform.setOrientation(look_at_orientation(self.start, self.target))
        if self.renderingForCapture:
            # a bounded run draws its frames at once, so make the first view's tiles before it starts
            for _ in range(12):
                self.streamed.prime(self.start, 700, timeout=120.0)
            drawn = len(self.streamed.children)
            wanted = len(self.streamed.tileset.root.children)
            print('streamed %d of %d tiles' % (drawn, wanted), flush=True)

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
        self.streamed.update_for_camera(tuple(self.platform.position[:3]), self.getViewPort()[1] or 700)
        result = super().Render(mode)  # type: ignore[misc]  # the interactive context's own Render
        if self.streamed.runtime.pending_uploads or not self.streamed.children:
            self.triggerRedraw(1)
        return result


@functools.cache
def viewer_context() -> Any:
    """The viewer over whichever interactive context the environment names."""
    base: Any = testingcontext.getInteractive()

    class TownContext(TownViewer, base):
        pass

    return TownContext


def view_town(tiles: TownTiles, *, start: tuple[float, float, float], reach: float, size: tuple[int, int] | None = None,
              target: tuple[float, float, float] | None = None, tour: float = 0.0) -> Any:
    """Open a window on the town and run until it is closed."""
    for name, value in DEFAULTS.items():
        renderoptions.default_env(name, value)
    context = viewer_context()
    context.tiles, context.start, context.reach = tiles, start, reach
    context.target, context.tour = target, tour
    return context.ContextMainLoop(size=size) if size else context.ContextMainLoop()
