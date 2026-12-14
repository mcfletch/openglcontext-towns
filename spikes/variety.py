"""Spike: one of each new building form in a row, for judging it up close: cross wing, arcade, civic hall, porch and each trade."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from openglcontext_towns.compose import build_building
from openglcontext_towns.engine import write_scene
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.house import HouseSpec
from openglcontext_towns.kit import kit_library
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream
from openglcontext_towns.views import View as Camera

BASE = HouseSpec(width=6.0, depth=8.0, storeys=(2.9, 2.5), jetty=(0.0, 0.4), plaster='plaster_cream', roof='roof_tile_red', ridge_axis='x',
                 pitch=46, style=('panel', 'panel'), shutters='shutter_green', chimney='ridge', door_x=0.15, ground='plaster', plinth=0.5)
SPECS = {
    'crosswing': replace(BASE, width=9.0, depth=10.0, storeys=(2.9, 2.5, 2.4), jetty=(0.0, 0.0, 0.0), cross_wing=0.42, cross_wing_side=1, cross_wing_proj=2.2,
                         plaster='plaster_ochre', door_x=0.2),
    'arcade': replace(BASE, width=11.0, depth=10.0, storeys=(3.6, 3.0, 2.6), jetty=(-2.4, 2.4, 0.0), arcade=True, roof='roof_tile_orange', plaster='plaster_white',
                      chimney='ridge', door_x=0.45, ground='stone', stone_storeys=0),
    'civic': replace(BASE, width=13.0, depth=11.0, storeys=(3.6, 3.2, 3.0), jetty=(0.0, 0.0, 0.0), civic=True, clock=True, facade='stone', ground='stone',
                     stone_storeys=3, roof='roof_slate', hip=True, pitch=36, front_gable=0.34, front_gable_at=0.5, door_x=0.46, shutters=None, plinth=0.0,
                     style=('panel',) * 3, chimney='ridge'),
    'porch': replace(BASE, width=6.4, porch=True, door_x=0.4),
    'bakery': replace(BASE, shop=True, trade='bakery', awning='awning_red', chimney='side'),
    'smithy': replace(BASE, shop=True, trade='smithy', ground='stone', stone_storeys=1, chimney='side', plaster='plaster_grey'),
    'tavern': replace(BASE, width=7.5, trade='tavern', sign=True, lanterns=1, plaster='plaster_ochre'),
    'butcher': replace(BASE, shop=True, trade='butcher', plaster='plaster_pink'),
    'chandler': replace(BASE, shop=True, trade='chandler', awning='awning_blue'),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--textures', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    library = kit_library(args.textures)
    mesh = MeshBuilder({name: library[name] for name in library._materials}, cell=0.5)
    x = -6.0
    cameras = []
    for name, spec in SPECS.items():
        stream = Stream(5, 'variety', name)
        frame = Frame(mesh, (x, 0.0, 0.0), 0.0, Weathering(stream.child('age'), age=0.5, height=sum(spec.storeys), size=(spec.width, spec.depth)))
        mesh.uv_offset = (stream.uniform(0, 7), stream.uniform(0, 7))
        with frame.active():
            build_building(frame, spec, stream)
        c = x + spec.width / 2
        cameras.append(Camera(name, (c + 2.0, 1.7, 11.0 + spec.width * 0.4), (c, 3.5, 0.0), 58.0))
        x += spec.width + 3.0
    mesh.uv_offset = (0.0, 0.0)
    mesh.color = None
    mesh.warp = None
    mesh.quad('cobble_warm', (-40, 0, 30), (x + 40, 0, 30), (x + 40, 0, 1.5), (-40, 0, 1.5), cell=8.0)
    mesh.quad('dirt_dark', (-40, -0.03, 1.5), (x + 40, -0.03, 1.5), (x + 40, -0.03, -30), (-40, -0.03, -30), cell=8.0)
    write_scene(mesh.mesh(), library, args.out, views=tuple(cameras))
    print('triangles', mesh.triangle_count())


if __name__ == '__main__':
    main()
