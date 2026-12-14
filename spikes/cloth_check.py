"""Spike: draw one market stall's cloth in an engine context and report whether the soft bodies run.

    OPENGLCONTEXT_AUTO_EXIT_FRAMES=150 python spikes/cloth_check.py --textures DIR
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from OpenGLContext import testingcontext

from openglcontext_towns.engine import MaterialCache, cloth_shapes
from openglcontext_towns.frame import Frame
from openglcontext_towns.kit import kit_library
from openglcontext_towns.landmarks import market_stall
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

OPTIONS = argparse.ArgumentParser()
OPTIONS.add_argument('--textures', type=Path, required=True)
ARGS = OPTIONS.parse_args()
LIBRARY = kit_library(ARGS.textures)


BASE: Any = testingcontext.getInteractive()


class Check(BASE):
    def OnInit(self) -> None:
        from OpenGLContext.scenegraph.scenegraph import SceneGraph
        mesh = MeshBuilder({n: LIBRARY[n] for n in LIBRARY._materials}, cell=1.0)
        market_stall(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0), 0.0, 0.0, 0.0, 0.0, Stream(1, 's'))
        self.sheets = mesh.cloths
        self.cloths = cloth_shapes(self.sheets, MaterialCache(LIBRARY), simulate=True)
        self.rest = [np.array(c.children[0].geometry.positions, copy=True) for c in self.cloths]
        self.sg = SceneGraph(children=self.cloths)
        self.frames = 0
        from OpenGLContext.move.followcam import look_at_orientation
        self.platform.setPosition((1.5, 1.8, 5.0))
        self.platform.setOrientation(look_at_orientation((1.5, 1.8, 5.0), (1.5, 2.0, 0.0)))

    def OnDraw(self, *args: Any, **named: Any) -> Any:
        result = super().OnDraw(*args, **named)
        self.frames += 1
        if self.frames == 100:
            for cloth, rest in zip(self.cloths, self.rest):
                made = cloth.soft_mesh(self)
                moved = float(np.abs(cloth.children[0].geometry.positions - rest).max())
                print('simulated', made is not None, 'writes', getattr(made, 'writes', None), 'max movement m', round(moved, 3))
        self.triggerRedraw(1)
        return result


if __name__ == '__main__':
    Check.ContextMainLoop()
