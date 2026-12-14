"""The painted facades of far houses follow the wall style of the house: studs about a metre apart and braced, close studs, or a grid."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.facades import BAY, STYLES, TONES, draw_bay
from openglcontext_towns.frame import Frame
from openglcontext_towns.house import HouseSpec, build_massing
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream


def posts(style: str, window: bool = False) -> int:
    """How many dark vertical members cross the middle of a bay picture's height, between its rails."""
    image = np.asarray(draw_bay(TONES['cream'], window=window, seed=3, style=style), dtype='f8')
    row = image[40]                                             # just under the head rail, where braces have met their studs
    dark = row.sum(axis=1) < 3 * 90
    return int(np.count_nonzero(dark[1:] & ~dark[:-1]))


def test_each_wall_style_draws_a_different_bay() -> None:
    images = [np.asarray(draw_bay(TONES['cream'], window=False, seed=3, style=s), dtype='f8') for s in STYLES]
    for a in range(len(images)):
        for b in range(a + 1, len(images)):
            assert float(np.abs(images[a] - images[b]).mean()) > 4.0


def test_close_studs_are_more_than_panel_studs_and_a_grid_has_few() -> None:
    assert posts('close') >= 8
    assert posts('panel') <= 5 and posts('grid') <= 4
    assert BAY == 2.6                                           # a close stud is 0.36 m apart: seven in a bay


def test_a_far_house_wears_the_facade_of_its_own_wall_style(library) -> None:
    for style in STYLES:
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
        spec = HouseSpec(width=7.0, depth=8.0, storeys=(2.8, 2.5), jetty=(0.0, 0.0), plaster='plaster_cream', style=(style, style), chimney='none',
                         door_x=0.7, ext_stair=False, wing=0.0, ivy=0.0, pots=0.0, dormers=0, ridge_axis='x')
        build_massing(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1), spec, Stream(1, 'h'))
        names = {p.extras['material'] for p in mesh.mesh().primitives}
        assert 'facade_cream_' + style in names and 'wall_cream_' + style in names
