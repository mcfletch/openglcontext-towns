"""Spike: the church alone, from a few distances."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from opengl_towns.church import build_church
from opengl_towns.dressing import ground_color
from opengl_towns.frame import Frame, Weathering
from opengl_towns.glb import Camera, Sun, write_glb
from opengl_towns.kit import kit_library
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.rng import Stream


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--textures', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    library = kit_library(args.textures)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.7)
    stream = Stream(5, 'church')
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, Weathering(stream.child('age'), age=0.7, height=19, size=(13, 30)))
    with frame.active():
        build_church(frame, stream)
    mesh.warp = None
    mesh.color = ground_color(2, 0.4)
    mesh.quad('grass', (-80, -0.02, 60), (80, -0.02, 60), (80, -0.02, -90), (-80, -0.02, -90), cell=20.0)
    mesh.quad('cobble_warm', (-3, 0.0, 22), (3, 0.0, 22), (3, 0.0, 3.2), (-3, 0.0, 3.2), cell=10.0)
    cameras = (
        Camera('front', (-9.0, 1.7, 17.0), (0.0, 7.5, 0.0), 58.0),
        Camera('door', (1.5, 1.5, 6.0), (0.0, 2.6, 3.0), 55.0),
        Camera('tower', (-6.0, 1.7, 11.0), (1.0, 14.0, 0.0), 62.0),
        Camera('side', (-26.0, 3.0, -10.0), (0.0, 7.0, -8.0), 50.0),
        Camera('aerial', (24.0, 20.0, 30.0), (0.0, 6.0, -8.0), 50.0),
        Camera('spire', (6.0, 12.0, 14.0), (0.0, 22.0, 0.0), 55.0),
    )
    sun = Sun(direction=(0.5, -0.5, -0.7), color=(1.0, 0.9, 0.72), lux=4.2)
    args.out.write_bytes(write_glb(mesh, library, cameras=cameras, sun=sun))
    print('triangles', mesh.triangle_count())


if __name__ == '__main__':
    main()
