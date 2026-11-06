"""Spike: one of each building type in a row, for judging the kit up close."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from opengl_towns.frame import Frame, Weathering
from opengl_towns.glb import Camera, Sun, write_glb
from opengl_towns.house import HouseSpec, build_house
from opengl_towns.kit import kit_library
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.rng import Stream

SPECS = [
    # thatched cottage
    HouseSpec(width=5.2, depth=6.5, storeys=(2.3, 1.9), jetty=(0, 0.0), plaster='plaster_worn', roof='thatch_gold',
              roof_edge='thatch_edge', roof_thick=0.3, ridge_axis='x', pitch=50, eave_overhang=0.5, gable_overhang=0.35,
              ground='plaster', style=('panel', 'panel'), shutters='shutter_green', chimney='side', door_x=0.2,
              flowers=True, plinth=0.6, dormers=0),
    # merchant house, stone below, timber above, oriel
    HouseSpec(width=7.0, depth=9.0, storeys=(3.2, 2.8, 2.4), jetty=(0, 0.0, 0.55), stone_storeys=1, plaster='plaster_cream',
              roof='roof_slate', ridge_axis='x', pitch=48, style=('panel', 'close', 'panel'), shutters='shutter_blue',
              chimney='ridge', dormers=2, door_x=0.4, oriel=0.7, lanterns=2, sign=True),
    # narrow tall gabled house
    HouseSpec(width=4.2, depth=9.0, storeys=(2.9, 2.5, 2.4, 2.0), jetty=(0, 0.5, 0.45, 0.4), plaster='plaster_ochre',
              roof='roof_tile_red', ridge_axis='z', pitch=56, ground='plaster', style=('panel', 'grid', 'close', 'panel'),
              shutters='shutter_red', chimney='ridge', door_x=0.6, flowers=True, barrels=2),
    # corner house with hip roof
    HouseSpec(width=6.5, depth=6.5, storeys=(2.8, 2.5, 2.3), jetty=(0, 0.45, 0.4), plaster='plaster_white',
              roof='roof_tile_orange', ridge_axis='x', pitch=42, hip=True, ground='plaster',
              style=('panel', 'panel', 'close'), shutters='shutter_green', chimney='ridge', door_x=0.1, shop=True,
              awning='awning_red', lanterns=1, barrels=1),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--textures', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    library = kit_library(args.textures)
    mesh = MeshBuilder({name: library[name] for name in library._materials}, cell=0.5)
    x = -12.0
    centres = []
    for k, spec in enumerate(SPECS):
        stream = Stream(11, 'gallery', k)
        weathering = Weathering(stream.child('age'), age=0.6, height=sum(spec.storeys), size=(spec.width, spec.depth))
        frame = Frame(mesh, (x, 0.0, 0.0), 0.0, weathering)
        mesh.uv_offset = (stream.uniform(0, 7), stream.uniform(0, 7))
        with frame.active():
            build_house(frame, spec, stream)
        centres.append(x + spec.width / 2)
        x += spec.width + 0.3
    mesh.uv_offset = (0.0, 0.0)
    mesh.color = None
    mesh.warp = None
    mesh.quad('cobble_warm', (-40, 0, 14), (40, 0, 14), (40, 0, 0), (-40, 0, 0), cell=8.0)
    mesh.quad('dirt_dark', (-40, -0.03, 0), (40, -0.03, 0), (40, -0.03, -30), (-40, -0.03, -30), cell=8.0)
    cameras = tuple(Camera('house%d' % k, (c + 3.0, 1.7, 9.5), (c, 4.2, 0.0), 58.0) for k, c in enumerate(centres)) + (
        Camera('row', (-4.0, 2.4, 20.0), (3.0, 4.6, 0.0), 52.0),
        Camera('door_stone', (centres[1] - 2.0, 1.5, 3.6), (centres[1] - 0.6, 1.2, 0.0), 55.0),
        Camera('door_timber', (centres[2] + 1.6, 1.5, 3.4), (centres[2] + 0.9, 1.2, 0.0), 55.0),
        Camera('door_cottage', (centres[0] - 1.6, 1.5, 3.4), (centres[0] - 1.8, 1.2, 0.0), 55.0),
        Camera('row_high', (-8.0, 9.0, 21.0), (3.0, 3.6, 0.0), 48.0),
    )
    sun = Sun(direction=(0.4, -0.5, -0.75), color=(1.0, 0.88, 0.7), lux=4.2)
    args.out.write_bytes(write_glb(mesh, library, cameras=cameras, sun=sun))
    print('triangles', mesh.triangle_count())


if __name__ == '__main__':
    main()
