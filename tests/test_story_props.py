"""Features a story places: a barricade across a street and a gibbet draw something where they stand."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.plan import Feature
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_town import small_plan


def drawn(library, feature: Feature) -> np.ndarray:
    town = Town(small_plan().with_feature(feature), RollingTerrain(3, relief=0.0))
    geometry = TownGeometry(town, library)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    geometry.landmarks(mesh, (-700.0, -700.0, 700.0, 700.0), 0)
    kinds = {'church', 'cathedral', 'castle', 'townhall', 'guildhall', 'market'}
    before = {f.id for f in town.plan.features if f.kind in kinds}
    assert feature.id not in before
    return np.concatenate([p.positions for p in mesh.mesh().primitives if len(p.positions)] or [np.zeros((0, 3))])


def near(points: np.ndarray, feature: Feature, reach: float) -> np.ndarray:
    px, pz = feature.position
    return points[(np.abs(points[:, 0] - px) < reach) & (np.abs(points[:, 2] - pz) < reach)]


def test_a_barricade_stands_across_the_width_it_is_given(library) -> None:
    feature = Feature('block', 'barricade', (500.0, 500.0), (7.0, 1.5), 0.0)
    points = near(drawn(library, feature), feature, 10.0)
    assert len(points) > 100
    assert np.ptp(points[:, 0]) >= 6.0 and np.ptp(points[:, 0]) <= 8.5       # across the street, not along it
    assert 1.0 <= points[:, 1].max() <= 2.2                                   # head high, a man cannot step over it


def test_a_barricade_turns_with_its_angle(library) -> None:
    feature = Feature('block', 'barricade', (500.0, 500.0), (7.0, 1.5), float(np.pi / 2))
    points = near(drawn(library, feature), feature, 10.0)
    assert np.ptp(points[:, 2]) >= 6.0 and np.ptp(points[:, 0]) < 3.0


def test_a_gibbet_is_a_post_with_an_arm_taller_than_a_man(library) -> None:
    feature = Feature('gibbet', 'gibbet', (500.0, 500.0), (3.0, 3.0), 0.0)
    points = near(drawn(library, feature), feature, 6.0)
    assert len(points) > 50
    assert 3.0 <= points[:, 1].max() <= 5.0


@pytest.mark.parametrize('kind', ['barricade', 'gibbet'])
def test_the_prop_is_the_same_each_time_it_is_built(library, kind: str) -> None:
    feature = Feature('p', kind, (500.0, 500.0), (5.0, 2.0), 0.3)
    a, b = drawn(library, feature), drawn(library, feature)
    assert np.array_equal(a, b)
