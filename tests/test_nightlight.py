"""Night in a town: the light of its lamps and lit windows, cast on what stands near them."""
from __future__ import annotations

import numpy as np
import pytest
from opengl_extrusions import Mesh, Primitive

from openglcontext_towns.nightlight import LAMP, Emitter, light_mesh
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_town import small_plan


def wall(material: str = 'plaster_white', at: float = 0.0, facing: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> Mesh:
    """One vertex at x = ``at`` and height 1.5 on a wall that faces ``facing``, white, with the lamp's usual surroundings."""
    positions = np.array([[at, 1.5, 0.0]] * 3, dtype='f4') + np.array([[0, 0, 0], [0.001, 0, 0], [0, 0.001, 0]], dtype='f4')
    return Mesh([Primitive({'POSITION': positions, 'NORMAL': np.array([facing] * 3, dtype='f4'), 'TEXCOORD_0': np.zeros((3, 2), dtype='f4'),
                            'COLOR_0': np.ones((3, 4), dtype='f4')}, np.array([0, 1, 2], dtype='u4'), material=0, extras={'material': material})],
                materials=[{'name': material}])


def colour(mesh: Mesh) -> np.ndarray:
    return mesh.primitives[0].attributes['COLOR_0'][0]


def lamp_at(z: float, y: float = 3.0) -> Emitter:
    return Emitter((0.0, y, z), LAMP.colour, LAMP.power, LAMP.radius)


def test_a_wall_facing_a_lamp_is_lit_and_a_nearer_one_more() -> None:
    near, far = colour(light_mesh(wall(), [lamp_at(1.5)])), colour(light_mesh(wall(), [lamp_at(7.0)]))
    assert near[:3].min() > 1.2 and far[:3].min() > 1.0 and near[0] > far[0]


def test_the_light_is_warm() -> None:
    lit = colour(light_mesh(wall(), [lamp_at(2.0)]))
    assert lit[0] > lit[1] > lit[2] >= 1.0


def test_a_wall_facing_away_and_a_wall_out_of_reach_stay_as_they_were() -> None:
    assert np.allclose(colour(light_mesh(wall(facing=(0.0, 0.0, -1.0)), [lamp_at(2.0)])), 1.0)
    assert np.allclose(colour(light_mesh(wall(), [lamp_at(LAMP.radius + 1.0)])), 1.0)


def test_light_from_several_lamps_adds() -> None:
    one = colour(light_mesh(wall(), [lamp_at(3.0)]))[0] - 1.0
    two = colour(light_mesh(wall(), [lamp_at(3.0), lamp_at(3.0)]))[0] - 1.0
    assert two == pytest.approx(2.0 * one, rel=1e-4)


def test_the_glow_decals_and_the_alpha_are_left_alone() -> None:
    assert np.allclose(colour(light_mesh(wall('light_pool'), [lamp_at(1.5)])), 1.0)
    assert colour(light_mesh(wall(), [lamp_at(1.5)]))[3] == pytest.approx(1.0)


def test_a_mesh_without_vertex_colours_gets_them() -> None:
    mesh = wall()
    del mesh.primitives[0].attributes['COLOR_0']
    assert colour(light_mesh(mesh, [lamp_at(1.5)]))[0] > 1.2


def test_with_no_lamps_the_mesh_is_returned_as_it_was() -> None:
    mesh = wall()
    assert light_mesh(mesh, []) is mesh


@pytest.fixture(scope='module')
def night(library) -> TownGeometry:
    return TownGeometry(Town(small_plan(mood='night'), RollingTerrain(3, relief=4.0)), library)


def test_a_night_town_has_lamps_and_lit_houses_to_light_a_tile(night: TownGeometry) -> None:
    sources = night.light_sources((-48.0, -48.0, 48.0, 48.0))
    assert len(sources) > 10
    assert {round(s.power, 2) for s in sources} >= {round(LAMP.power, 2)}
    assert all(s.position[1] > night.height(s.position[0], s.position[2]) + 0.5 for s in sources)


def test_a_lamp_beside_a_tile_lights_its_edge(night: TownGeometry) -> None:
    bounds = (0.0, 0.0, 48.0, 48.0)
    inside = night.light_sources(bounds)
    reaching = [s for s in night.light_sources((bounds[0] - 14.0, bounds[1] - 14.0, bounds[2] + 14.0, bounds[3] + 14.0))
                if not (bounds[0] <= s.position[0] < bounds[2] and bounds[1] <= s.position[2] < bounds[3])]
    assert reaching and len(night.light_sources(bounds)) >= len(inside)
    assert any(s in night.light_sources(bounds) for s in reaching)


def test_a_day_town_gives_no_light(library) -> None:
    day = TownGeometry(Town(small_plan(mood='day'), RollingTerrain(3, relief=4.0)), library)
    assert day.light_sources((-48.0, -48.0, 48.0, 48.0)) == []


def test_a_night_tile_is_brighter_where_a_lamp_stands_than_the_same_tile_by_day(library) -> None:
    town_night = TownGeometry(Town(small_plan(mood='night'), RollingTerrain(3, relief=4.0)), library)
    town_day = TownGeometry(Town(small_plan(mood='day'), RollingTerrain(3, relief=4.0)), library)
    bounds = (-48.0, -48.0, 0.0, 0.0)
    lit = np.concatenate([p.attributes['COLOR_0'][:, :3].max(axis=1) for p in town_night.region(bounds, (-24.0, -24.0)).primitives])
    plain = np.concatenate([p.attributes['COLOR_0'][:, :3].max(axis=1) for p in town_day.region(bounds, (-24.0, -24.0)).primitives])
    assert float(lit.max()) > float(plain.max()) + 0.5
