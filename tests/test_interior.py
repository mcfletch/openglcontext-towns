from __future__ import annotations

import numpy as np

from opengl_towns.interior import build_interior
from opengl_towns.plan import Feature, TownPlan, World
from opengl_towns.terrain import FlatTerrain
from opengl_towns.town import Town


def make_town() -> Town:
    plan = TownPlan(world=World(seed=4, radius=140.0)).with_feature(Feature('m', 'market', (0.0, 0.0), size=(30.0, 22.0)))
    return Town(plan, FlatTerrain())


def test_interior_has_floors_walls_and_furniture(library) -> None:
    town = make_town()
    spec = next(b for b in town.buildings if len(b.house.storeys) >= 2 and b.kind in ('house', 'tenement'))
    mesh = build_interior(spec, library, town.seed)
    mesh.validate()
    names = {p.extras['material'] for p in mesh.primitives}
    assert {'oak_mid', 'plaster_worn', 'oak_dark'} <= names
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
