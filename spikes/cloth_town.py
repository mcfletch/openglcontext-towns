"""Spike: stream the market of a town and report how many of its awnings are simulated.

    OPENGLCONTEXT_AUTO_EXIT_FRAMES=150 python spikes/cloth_town.py --textures DIR
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from openglcontext_towns.bin.town import sample_plan, views_for
from openglcontext_towns.kit import kit_library
from openglcontext_towns.streaming import TownTiles
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town
from openglcontext_towns.viewer import viewer_context

OPTIONS = argparse.ArgumentParser()
OPTIONS.add_argument('--textures', type=Path, required=True)
ARGS = OPTIONS.parse_args()


def cloths(node: Any) -> list[Any]:
    from OpenGLContext.scenegraph.softnodes import Cloth
    found = [node] if isinstance(node, Cloth) else []
    for child in getattr(node, 'children', ()):
        found.extend(cloths(child))
    return found


BASE: Any = viewer_context()


class Check(BASE):
    frames = 0

    def OnDraw(self, *args: Any, **named: Any) -> Any:
        result = super().OnDraw(*args, **named)
        self.frames += 1
        if self.frames == 60:
            found = cloths(self.streamed)
            live = [c for c in found if c.soft_mesh(self) is not None]
            moved = [float(np.abs(c.children[0].geometry.positions - c.children[0].geometry.positions[0]).max()) for c in live[:3]]
            print('cloth nodes', len(found), 'simulated', len(live), 'sample extents', moved, flush=True)
        return result


def main() -> None:
    library = kit_library(ARGS.textures)
    town = Town(sample_plan(4, 230.0, 1300, 'fantasy'), RollingTerrain(104, relief=8.0))
    geometry = TownGeometry(town, library)
    tiles = TownTiles(geometry, library, cell=48.0, near=50.0, mid=100.0)
    view = {v.name: v for v in views_for(town, 105.0)}['stalls']
    for name, value in {'tiles': tiles, 'start': tuple(view.eye), 'reach': 110.0, 'target': tuple(view.target), 'tour': 0.0, 'mood': 'day'}.items():
        setattr(Check, name, value)
    Check.ContextMainLoop()


if __name__ == '__main__':
    main()
