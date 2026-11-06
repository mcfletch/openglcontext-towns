"""Spike: a street of town houses, rendered through oglc-view to judge the kit.

    python spikes/street.py --textures DIR --out street.glb
    oglc-view street.glb --camera street --capture-image street.png --size 1600x900
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from opengl_towns.church import build_church
from opengl_towns.dressing import ground_color, scatter_street
from opengl_towns.frame import Frame, Weathering
from opengl_towns.glb import Camera, Sun, write_glb
from opengl_towns.house import HouseSpec, build_house
from opengl_towns.kit import kit_library
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.props import barrel, crate
from opengl_towns.rng import Stream


def H(**kw: object) -> HouseSpec:
    return HouseSpec(**kw)  # type: ignore[arg-type]


# the north side of the street, west to east; fronts face south (+z)
NORTH = [
    H(width=5.6, depth=9, storeys=(2.9, 2.5, 2.3), jetty=(0, .5, .4), plaster='plaster_cream', roof='roof_tile_red',
      ridge_axis='z', pitch=52, ground='plaster', style=('panel', 'panel', 'close'), shutters='shutter_green',
      chimney='side', door_x=0.15, flowers=True, lanterns=1, oriel=0.5),
    H(width=4.4, depth=9, storeys=(3.0, 2.5, 2.3, 1.9), jetty=(0, .45, .4, .3), plaster='plaster_ochre',
      roof='roof_tile_orange', ridge_axis='z', pitch=55, ground='plaster', style=('panel', 'grid', 'panel', 'close'),
      shutters='shutter_blue', chimney='ridge', door_x=0.55, barrels=2),
    H(width=6.4, depth=8, storeys=(3.0, 2.5, 2.2), jetty=(0, .5, .4), plaster='plaster_white', roof='roof_tile_brown',
      ridge_axis='x', pitch=46, ground='plaster', style=('close', 'panel', 'panel'), shop=True, awning='awning_red',
      shutters='shutter_red', chimney='side', dormers=2, door_x=0.04, sign=True),
    H(width=5.0, depth=9, storeys=(2.8, 2.5, 2.3), jetty=(0, .5, .4), plaster='plaster_pink', roof='roof_tile_red',
      ridge_axis='z', pitch=50, ground='plaster', style=('panel', 'close', 'panel'), shutters='shutter_green',
      chimney='ridge', door_x=0.7, flowers=True, lanterns=1),
    H(width=6.0, depth=8, storeys=(3.0, 2.6, 2.3), jetty=(0, .4, .4), plaster='plaster_sage', roof='roof_slate',
      ridge_axis='x', pitch=44, ground='plaster', style=('grid', 'grid', 'close'), shop=True, awning='awning_blue',
      shutters='shutter_blue', chimney='side', dormers=1, door_x=0.05),
]
# the south side, east to west (turned half a turn), fronts face north (-z)
SOUTH = [
    H(width=6.0, depth=9, storeys=(2.9, 2.5, 2.3), jetty=(0, .45, .4), plaster='plaster_terracotta',
      roof='roof_tile_orange', ridge_axis='z', pitch=50, ground='plaster', style=('panel', 'panel', 'panel'),
      shutters='shutter_red', chimney='side', door_x=0.5, sign=True, barrels=1, oriel=0.55),
    H(width=4.6, depth=8, storeys=(3.0, 2.5, 2.3), jetty=(0, .5, .35), plaster='plaster_cream', roof='roof_tile_red',
      ridge_axis='x', pitch=48, ground='plaster', style=('panel', 'panel', 'close'), shop=True, awning='awning_ochre',
      shutters='shutter_green', chimney='ridge', dormers=1, door_x=0.05, lanterns=1),
    H(width=5.4, depth=9, storeys=(2.8, 2.6, 2.3, 1.8), jetty=(0, .5, .4, .35), plaster='plaster_white',
      roof='roof_tile_brown', ridge_axis='z', pitch=54, ground='plaster', style=('panel', 'grid', 'close', 'panel'),
      shutters='shutter_blue', chimney='side', door_x=0.2, flowers=True),
    H(width=6.2, depth=8, storeys=(3.0, 2.4, 2.2), jetty=(0, .45, .4), plaster='plaster_ochre', roof='roof_tile_red',
      ridge_axis='x', pitch=45, ground='plaster', style=('panel', 'panel', 'panel'), shop=True, awning='awning_green',
      shutters='shutter_red', chimney='ridge', dormers=2, door_x=0.06, sign=True, lanterns=1),
    H(width=5.0, depth=9, storeys=(2.8, 2.5, 2.3), jetty=(0, .5, .4), plaster='plaster_pink', roof='roof_tile_orange',
      ridge_axis='z', pitch=51, ground='plaster', style=('close', 'panel', 'panel'), shutters='shutter_green',
      chimney='side', door_x=0.6),
]


def build_side(mesh: MeshBuilder, specs: list[HouseSpec], start_x: float, z: float, yaw: float, seed: int) -> None:
    x = start_x
    sign = 1.0 if abs(yaw) < 1e-6 else -1.0
    for k, spec in enumerate(specs):
        stream = Stream(seed, 'house', k)
        weathering = Weathering(stream.child('age'), age=0.5 + 0.3 * stream.uniform(), height=sum(spec.storeys),
                                size=(spec.width, spec.depth))
        frame = Frame(mesh, (x, 0.0, z), yaw, weathering)
        mesh.uv_offset = (stream.uniform(0, 7), stream.uniform(0, 7))
        with frame.active():
            build_house(frame, spec, stream)
        x += sign * spec.width


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--textures', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    library = kit_library(args.textures)
    mesh = MeshBuilder({name: library[name] for name in library._materials}, cell=0.6)
    build_side(mesh, NORTH, -13.0, -3.4, 0.0, 1)
    build_side(mesh, SOUTH, 14.0, 3.4, math.pi, 2)
    church = Frame(mesh, (36.0, 0.0, 0.0), -math.pi / 2, Weathering(Stream(5, 'church'), age=0.7, height=19, size=(9, 20)))
    with church.active():
        build_church(church, Stream(5, 'church'))
    mesh.uv_offset = (0.0, 0.0)
    mesh.warp = None
    mesh.color = ground_color(3, 0.7)
    mesh.quad('cobble_warm', (-30, 0, 3.4), (60, 0, 3.4), (60, 0, -3.4), (-30, 0, -3.4), cell=8.0)
    mesh.quad('dirt_dark', (-30, -0.03, -3.4), (60, -0.03, -3.4), (60, -0.03, -16), (-30, -0.03, -16), cell=8.0)
    mesh.quad('dirt_dark', (-30, -0.03, 16), (60, -0.03, 16), (60, -0.03, 3.4), (-30, -0.03, 3.4), cell=8.0)
    # kerb stones along both fronts and a gutter down the middle
    for z in (-3.4, 3.4):
        mesh.box('stone_dark', (-30.0, 0.0, z - 0.15), __import__('numpy').eye(3), (90.0, 0.07, 0.3))
    dress = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    scatter_street(mesh, dress, x0=-28.0, x1=34.0, z0=-3.0, z1=3.0, y=0.0, stream=Stream(9, 'street'), mud=1.3,
                   litter=0.8, puddles=1.3)
    mesh.color = None
    cameras = (
        Camera('street', (-22.0, 1.65, 1.1), (6.0, 4.6, -0.2), 54.0),
        Camera('aerial', (-16.0, 13.0, 16.0), (0.0, 2.0, -2.0), 50.0),
        Camera('close', (-6.0, 1.7, 1.6), (-4.5, 3.6, -3.4), 64.0),
        Camera('square', (-2.0, 2.2, 2.4), (3.0, 3.6, -4.0), 62.0),
    )
    sun = Sun(direction=(0.5, -0.42, -0.62), color=(1.0, 0.86, 0.66), lux=4.2)
    args.out.write_bytes(write_glb(mesh, library, cameras=cameras, sun=sun))
    print('triangles', mesh.triangle_count(), 'bytes', args.out.stat().st_size)


if __name__ == '__main__':
    main()
