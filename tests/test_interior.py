from __future__ import annotations

import numpy as np

from openglcontext_towns.interior import build_interior
from openglcontext_towns.plan import Feature, TownPlan, World
from openglcontext_towns.terrain import FlatTerrain
from openglcontext_towns.town import Town


def make_town() -> Town:
    plan = TownPlan(world=World(seed=4, radius=140.0)).with_feature(Feature('m', 'market', (0.0, 0.0), size=(30.0, 22.0)))
    return Town(plan, FlatTerrain())


def test_interior_has_floors_walls_and_furniture(library) -> None:
    town = make_town()
    spec = next(b for b in town.buildings if len(b.house.storeys) >= 2 and b.kind in ('house', 'tenement'))
    mesh = build_interior(spec, library, town.seed)
    mesh.validate()
    names = {p.extras['material'] for p in mesh.primitives}
    assert {'oak_mid', 'oak_dark'} <= names
    assert names & {'plaster_cream', 'plaster_white', 'plaster_ochre'}
    assert sum(len(p.indices) // 3 for p in mesh.primitives) > 300


def test_interior_stays_inside_the_building(library) -> None:
    town = make_town()
    spec = next(b for b in town.buildings if b.kind == 'house')
    mesh = build_interior(spec, library, town.seed)
    positions = np.concatenate([p.positions for p in mesh.primitives])
    h = spec.house
    assert positions[:, 0].min() > -0.2 and positions[:, 0].max() < h.width + 0.2
    assert positions[:, 2].min() > -h.depth - 0.2
    assert positions[:, 1].min() > -0.1 and positions[:, 1].max() < sum(h.storeys) + 0.1


def test_interior_is_repeatable(library) -> None:
    town = make_town()
    spec = town.buildings[7]
    a = build_interior(spec, library, town.seed)
    b = build_interior(spec, library, town.seed)
    assert all(np.array_equal(x.positions, y.positions) for x, y in zip(a.primitives, b.primitives))


def test_interior_is_placed_where_the_building_stands(library) -> None:
    from openglcontext_towns.meshbuilder import MeshBuilder
    from openglcontext_towns.tiles import TownGeometry
    town = make_town()
    geometry = TownGeometry(town, library)
    spec = next(b for b in town.buildings if b.kind == 'house')
    mesh = MeshBuilder({name: library[name] for name in library._materials}, cell=1.0)
    geometry.interior(mesh, spec)
    pos = np.concatenate([p.positions for p in mesh.mesh().primitives])
    centre = pos[:, [0, 2]].mean(axis=0)
    assert np.hypot(*(centre - np.array(spec.origin))) < max(spec.house.width, spec.house.depth)
    base, _ = geometry.floor_level(spec)
    assert pos[:, 1].min() > base - 0.1
