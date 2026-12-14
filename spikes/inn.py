"""Spike: a coaching inn with a yard, a stable and a shed, on the edge of a town where it is less crowded."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from openglcontext_towns.dressing import blotch, ground_color, litter_pile, puddle
from openglcontext_towns.engine import write_scene
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.house import HouseSpec, build_house
from openglcontext_towns.kit import kit_library
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.outbuildings import (
    ShedSpec,
    StableSpec,
    build_shed,
    build_stable,
    gallery,
    outside_stair,
)
from openglcontext_towns.props import barrel, crate
from openglcontext_towns.rng import Stream
from openglcontext_towns.views import View as Camera
from openglcontext_towns.yard import cart, fence, haystack, hitching_rail, tree, trough, well, woodpile


def place(mesh: MeshBuilder, origin: tuple[float, float, float], yaw: float, stream: Stream, height: float,
          size: tuple[float, float], age: float = 0.7) -> Frame:
    weathering = Weathering(stream.child('age'), age=age, height=height, size=size)
    mesh.uv_offset = (stream.uniform(0, 9), stream.uniform(0, 9))
    return Frame(mesh, origin, yaw, weathering)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--textures', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    library = kit_library(args.textures)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.6)
    seed = Stream(21, 'inn')

    # the inn: three storeys along the street, with a carriage arch to the yard
    inn_spec = HouseSpec(width=17.0, depth=7.5, storeys=(3.3, 2.8, 2.5), jetty=(0, 0.55, 0.45), plaster='plaster_white',
                         roof='roof_tile_red', ridge_axis='x', pitch=47, ground='plaster', stone_storeys=0,
                         style=('panel', 'panel', 'close'), shutters='shutter_green', chimney='ridge', dormers=3,
                         door_x=0.04, arch=0.52, lanterns=2, sign=True, flowers=True, plinth=0.7, ivy=0.0, pots=0.0)
    f = place(mesh, (0.0, 0.0, 0.0), 0.0, seed.child('inn'), 8.6, (17, 7.5))
    with f.active():
        build_house(f, inn_spec, seed.child('inn'))
    # two wings with galleries, facing each other across the yard
    for tag, origin, yaw, plaster in (('w', (0.0, 0.0, -8.0), math.pi / 2, 'plaster_cream'),
                                      ('e', (17.0, 0.0, -20.0), -math.pi / 2, 'plaster_ochre')):
        spec = HouseSpec(width=12.0, depth=5.5, storeys=(2.7, 2.5), jetty=(0, 0), plaster=plaster, roof='roof_tile_brown',
                         ridge_axis='x', pitch=44, ground='plaster', style=('panel', 'panel'), shutters='shutter_red',
                         chimney='side', door_x=0.1, plinth=0.5, flowers=False, ivy=0.5, pots=0.0, dormers=0)
        st = seed.child('wing', tag)
        fr = place(mesh, origin, yaw, st, 5.2, (12, 5.5))
        with fr.active():
            build_house(fr, spec, st)
            gallery(fr, 0.4, 11.6, 2.7, 0.0, 1.5)
            outside_stair(fr, 0.3, 1.5, 2.7, 3.4)
    # the stable across the back of the yard
    st = seed.child('stable')
    fr = place(mesh, (1.5, 0.0, -23.0), 0.0, st, 4.5, (13, 5.2))
    with fr.active():
        build_stable(fr, StableSpec(length=14.0, depth=5.2, stalls=4), st)
    # a shed beside it
    st = seed.child('shed')
    fr = place(mesh, (-6.0, 0.0, -23.0), math.pi / 2, st, 3.0, (4.6, 3.4))
    with fr.active():
        build_shed(fr, ShedSpec(width=4.8, depth=3.4, roof='thatch_gold'), st)
    # yard furniture
    f = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    y = seed.child('yard')
    well(f, 8.0, -14.0, y.child('well'))
    trough(f, 5.0, -21.0, 2.2, 0.0)
    cart(f, 12.5, -17.0, 0.5, y.child('cart'), loaded='hay')
    cart(f, 3.5, -12.0, -0.3, y.child('cart2'), loaded='barrels')
    haystack(f, 18.5, -26.0, 1.9, 3.4, y.child('rick'))
    haystack(f, -2.8, -28.0, 1.5, 2.6, y.child('rick2'))
    woodpile(f, -7.8, -27.5, 2.4, 1.2, math.pi / 2, y.child('wood'))
    hitching_rail(f, (3.0, -22.2), (12.0, -22.2))
    for p in ((1.5, -9.5), (2.5, -9.7), (14.5, -9.4)):
        barrel(f, (p[0], 0.0, p[1]), 0.33, 0.85)
    crate(f, (5.5, 0.0, -9.5))
    crate(f, (5.5, 0.55, -9.45), (0.5, 0.4, 0.45))
    fence(f, (-0.2, -19.0), (1.4, -22.8), stream=y.child('f1'))
    fence(f, (16.2, -19.0), (14.7, -22.8), stream=y.child('f2'))
    fence(f, (-8.0, -19.5), (-0.2, -19.2), stream=y.child('f3'))
    for k in range(16):
        s = y.child('litter', k)
        litter_pile(f, s.uniform(0.5, 16.0), 0.0, s.uniform(-21.5, -9.0), s,
                    s.choice(('hay', 'manure', 'rubbish', 'sacks'), (4.0, 2.0, 1.0, 1.0)))
    # trees round the edge
    for k, (tx, tz, th) in enumerate(((-14, -12, 9), (-12, -30, 8), (-18, -22, 10), (27, -11, 9.5), (25, -29, 8.5),
                                      (30, -20, 10), (9, -40, 9), (-2, -42, 8), (20, -40, 9.5), (-20, 2, 8.5),
                                      (36, 6, 9))):
        tree(f, tx, tz, th, y.child('tree', k))
    # ground
    mesh.warp = None
    mesh.uv_offset = (0.0, 0.0)
    mesh.color = ground_color(11, 0.9)
    mesh.quad('yard_mud', (-9, 0.0, 0.2), (23, 0.0, 0.2), (23, 0.0, -29), (-9, 0.0, -29), cell=8.0)
    mesh.color = ground_color(12, 0.5)
    mesh.quad('cobble_warm', (-40, 0.0, 12), (60, 0.0, 12), (60, 0.0, 0.2), (-40, 0.0, 0.2), cell=8.0)
    mesh.color = ground_color(13, 0.2)
    mesh.quad('grass', (-70, -0.04, 40), (90, -0.04, 40), (90, -0.04, 12), (-70, -0.04, 12), cell=20.0)
    mesh.quad('grass', (-70, -0.04, 12), (-9, -0.04, 12), (-9, -0.04, -60), (-70, -0.04, -60), cell=20.0)
    mesh.quad('grass', (23, -0.04, 12), (90, -0.04, 12), (90, -0.04, -60), (23, -0.04, -60), cell=20.0)
    mesh.quad('grass', (-9, -0.04, -29), (23, -0.04, -29), (23, -0.04, -60), (-9, -0.04, -60), cell=20.0)
    mesh.quad('grass', (-9, -0.04, -8), (-9, -0.04, -29), (-9, -0.04, -29), (-9, -0.04, -8), cell=20.0) if False else None
    mesh.color = None
    for k in range(34):
        s = y.child('mud', k)
        blotch(mesh, 'mud', s.uniform(-6, 20), s.uniform(-26, -8.5), 0.0, s.uniform(0.7, 2.2), s,
               stretch=(s.uniform(1, 2.2), 1.0), angle=s.uniform(0, 3), colour=(0.7, 0.66, 0.6))
    for k in range(14):
        s = y.child('pud', k)
        puddle(mesh, s.uniform(-4, 20), s.uniform(-25, -9), 0.0, s.uniform(0.5, 1.4), s)
    for k in range(10):
        s = y.child('hay', k)
        blotch(mesh, 'hay', s.uniform(0, 16), s.uniform(-25, -9), 0.0, s.uniform(0.5, 1.2), s, stretch=(1.6, 1.0),
               angle=s.uniform(0, 3), colour=(0.9, 0.85, 0.7))
    cameras = (
        Camera('arch', (8.7, 1.65, 10.5), (8.7, 2.4, -20.0), 56.0),
        Camera('street', (-14.0, 1.7, 8.0), (10.0, 4.0, 0.0), 58.0),
        Camera('yard', (13.5, 1.8, -9.5), (4.5, 2.6, -24.0), 62.0),
        Camera('yard_west', (11.0, 1.7, -14.5), (0.0, 3.0, -14.0), 62.0),
        Camera('stable', (4.0, 1.6, -15.5), (8.0, 2.0, -25.0), 55.0),
        Camera('aerial', (34.0, 24.0, 24.0), (8.0, 2.0, -16.0), 52.0),
        Camera('top', (8.0, 80.0, -11.9), (8.0, 0.0, -12.0), 55.0),
        Camera('aerial_back', (-22.0, 18.0, -50.0), (8.0, 2.0, -14.0), 52.0),
    )
    write_scene(mesh.mesh(), library, args.out, views=tuple(cameras))
    print('triangles', mesh.triangle_count())


if __name__ == '__main__':
    main()
