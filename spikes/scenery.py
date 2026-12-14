"""Spike: each piece of street furniture and scenery on a strip of ground, for judging it up close."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from openglcontext_towns.engine import write_scene
from openglcontext_towns.frame import Frame
from openglcontext_towns.kit import kit_library
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream
from openglcontext_towns.scenery import (
    embankment,
    fountain,
    lamp_post,
    plank_walk,
    planter,
    rock_cluster,
    ruin,
)
from openglcontext_towns.views import View as Camera


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--textures', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    library = kit_library(args.textures)
    mesh = MeshBuilder({name: library[name] for name in library._materials}, cell=0.5)
    mesh.color = None
    mesh.warp = None
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    mesh.quad('cobble_warm', (-14, 0, 8), (24, 0, 8), (24, 0, 0), (-14, 0, 0), cell=4.0)
    mesh.quad('grass', (-14, -0.02, 0), (24, -0.02, 0), (24, -0.02, -16), (-14, -0.02, -16), cell=4.0)
    s = Stream(7, 'spike')
    lamp_post(frame, -11.0, 0.0, 4.0, 0.0, s.child('lamp'))
    for k in range(3):
        planter(frame, -8.0 + k * 1.6, 0.0, 4.0, 0.0, s.child('planter', k), length=1.1)
    fountain(frame, -3.0, 0.0, 3.0, s.child('fountain'))
    rock_cluster(frame, 2.0, 0.0, -3.0, 2.0, s.child('rocks'), count=5)
    ruin(frame, 6.0, 0.0, 0.0, 0.0, s.child('ruin'), width=6.5, depth=5.0)
    plank_walk(frame, np.array([14.0, 4.0]), np.array([14.0, -3.0]), 1.2, s.child('plank'))
    embankment(frame, np.array([17.0, 6.0]), np.array([24.0, 6.0]), -0.8, 0.9)
    cameras = (
        Camera('lamp', (-9.0, 1.8, 8.0), (-9.0, 1.6, 4.0), 55.0),
        Camera('fountain', (-4.5, 2.0, 7.5), (-3.0, 1.0, 3.0), 55.0),
        Camera('rocks', (0.0, 1.6, 2.5), (2.0, 0.4, -3.0), 55.0),
        Camera('ruin', (4.0, 2.2, 7.0), (7.5, 1.4, -2.0), 55.0),
        Camera('plank', (11.0, 2.4, 6.0), (14.0, 1.2, 0.0), 55.0),
        Camera('bank', (19.0, 1.8, 10.0), (20.0, 0.2, 6.0), 55.0),
        Camera('all', (4.0, 5.0, 16.0), (4.0, 0.8, 0.0), 60.0),
    )
    write_scene(mesh.mesh(), library, args.out, views=cameras)


if __name__ == '__main__':
    main()
