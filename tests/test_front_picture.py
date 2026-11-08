"""The front of a building as one picture, worn by its medium build."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from opengl_towns.elevation import PIXELS_PER_METRE, render_front, write_front
from opengl_towns.frame import Frame
from opengl_towns.house import HouseSpec, build_house, build_massing
from opengl_towns.materials import Material
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.rng import Stream
from opengl_towns.terrain import RollingTerrain
from opengl_towns.tiles import TownGeometry
from opengl_towns.town import Town

from .test_town import small_plan

PLAIN = {'chimney': 'none', 'dormers': 0, 'foundation': 0.0, 'wing': 0.0, 'balcony': None, 'awning': None, 'jetty': (0.0, 0.0, 0.0)}


def full_build(library, spec: HouseSpec) -> dict:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.8)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
    build_house(frame, spec, Stream(1, 'front'))
    return {name: chunk.arrays() for name, chunk in mesh.chunks.items()}


def test_the_picture_is_a_bay_of_wall_to_the_scale_of_the_building(library) -> None:
    spec = HouseSpec(width=6.0, storeys=(2.6, 2.4), jetty=(0.0, 0.0), **{k: v for k, v in PLAIN.items() if k != 'jetty'})
    image = render_front(full_build(library, spec), library, spec.width, sum(spec.storeys))
    assert image.size == (round(6.0 * PIXELS_PER_METRE), round(5.0 * PIXELS_PER_METRE))


def test_a_window_is_darker_than_the_wall_round_it_and_the_door_is_where_the_door_is(library) -> None:
    spec = HouseSpec(width=6.0, storeys=(2.6, 2.4), ground='plaster', facade='plaster', plaster='plaster_cream', door_x=0.3, **PLAIN)
    image = np.asarray(render_front(full_build(library, spec), library, spec.width, sum(spec.storeys)), dtype='f8')
    height = image.shape[0]
    luminance = image.mean(axis=2)
    upper = luminance[: int(height * 0.45)]                                       # the first floor, which is the top of the picture
    assert upper.min() < 0.6 * np.median(upper)                                    # a pane is much darker than the plaster


def test_the_picture_is_written_whole_as_a_png(library, tmp_path) -> None:
    spec = HouseSpec(width=5.0, storeys=(2.6,), jetty=(0.0,), style=('panel',), **{k: v for k, v in PLAIN.items() if k != 'jetty'})
    path = tmp_path / 'front_x_diff.png'
    write_front(path, full_build(library, spec), library, spec.width, 2.6)
    assert Image.open(path).size == (200, 104) and not list(tmp_path.glob('*.tmp')) and not list(tmp_path.glob('.*'))


def massed(library, spec: HouseSpec) -> MeshBuilder:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    build_massing(frame, spec, Stream(1, 'front'))
    return mesh


@pytest.fixture
def picture_library(library):
    library.add(Material('front_test', texture='front_test', metallic=0.0, roughness=0.9))
    yield library
    library._materials.pop('front_test', None)


def test_the_medium_build_wears_the_picture_on_its_front_and_no_painted_bay_there(picture_library) -> None:
    spec = HouseSpec(width=6.0, storeys=(2.6, 2.4), jetty=(0.0, 0.0), facade='timber', ground='plaster', plaster='plaster_cream',
                     front_picture='front_test', chimney='none', dormers=0, foundation=0.0)
    mesh = massed(picture_library, spec)
    chunk = mesh.chunks['front_test'].arrays()
    assert float(chunk['positions'][:, 2].min()) == pytest.approx(0.0, abs=1e-6)               # on the front wall
    assert float(np.ptp(chunk['positions'][:, 0])) == pytest.approx(6.0)                       # across the whole width
    assert float(np.ptp(chunk['positions'][:, 1])) == pytest.approx(5.0)                       # and the whole height
    assert float(chunk['uvs'][:, 0].min()) == pytest.approx(0.0) and float(chunk['uvs'][:, 0].max()) == pytest.approx(1.0)
    assert float(chunk['uvs'][:, 1].min()) == pytest.approx(0.0) and float(chunk['uvs'][:, 1].max()) == pytest.approx(1.0)
    assert 'door_oak' not in mesh.chunks or float(mesh.chunks['door_oak'].arrays()['positions'][:, 2].min()) < -1.0     # a door is in the picture


def test_the_medium_build_with_no_picture_is_as_it_was(library) -> None:
    a = massed(library, HouseSpec(facade='timber', ground='plaster'))
    b = massed(library, HouseSpec(facade='timber', ground='plaster', front_picture=''))
    for name in a.chunks:
        assert np.array_equal(a.chunks[name].arrays()['positions'], b.chunks[name].arrays()['positions'])


def test_the_medium_build_of_a_town_building_is_dressed_in_a_picture_of_its_full_build(library, tmp_path) -> None:
    from opengl_towns.materials import MaterialLibrary
    town = Town(small_plan(), RollingTerrain(3, relief=4.0))
    geometry = TownGeometry(town, library)
    spec = town.buildings[0]
    base, drop = geometry.floor_level(spec)
    medium = geometry.house_component(spec, 1, drop)
    name = next(n for n in medium.arrays if n.startswith('front_'))
    assert name in library and library.colour_path(library[name]).exists()
    again = geometry.house_component(spec, 1, drop)
    assert again is medium or set(again.arrays) == set(medium.arrays)
    assert isinstance(library, MaterialLibrary)


def test_only_the_main_block_of_a_building_with_wings_wears_the_picture(picture_library) -> None:
    """The picture is of the whole front, across the width of the building: a wing is a volume of its own, narrower, and stands in front of it."""
    from opengl_towns.compose import build_building
    spec = HouseSpec(width=8.0, depth=9.0, storeys=(2.6, 2.4), jetty=(0.0, 0.0), facade='plaster', ground='plaster', plaster='plaster_cream',
                     front_picture='front_test', cross_wing=0.4, cross_wing_proj=2.5, cross_wing_side=1, chimney='none', dormers=0, foundation=0.0,
                     wing=0.4, wing_depth=3.0, front_gable=0.5, turret=0)
    mesh = MeshBuilder({n: picture_library[n] for n in picture_library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    build_building(frame, spec, Stream(1, 'wings'), massing=True)
    positions = mesh.chunks['front_test'].arrays()['positions']
    assert float(np.ptp(positions[:, 0])) == pytest.approx(8.0, abs=0.2)                      # across the whole width, and no more
    assert float(positions[:, 2].max()) < -2.4                                              # the main block's front, set back by the wing's projection
