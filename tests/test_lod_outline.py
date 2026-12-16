"""The medium build of a building stands where the full build stands: its footing goes as deep and its outline reaches as far."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_town import small_plan


@pytest.fixture(scope='module')
def geometry(library) -> TownGeometry:
    return TownGeometry(Town(small_plan(), RollingTerrain(3, relief=4.0)), library)


def extent(component) -> tuple[np.ndarray, np.ndarray]:
    points = np.concatenate([a['positions'] for a in component.arrays.values() if len(a['positions'])])
    return points.min(axis=0), points.max(axis=0)


def sample(geometry: TownGeometry) -> list:
    seen, out = set(), []
    for spec in geometry.town.buildings:
        key = (spec.kind, spec.house.trade)
        if key not in seen:
            seen.add(key)
            out.append(spec)
    return out


def test_the_medium_build_has_the_footing_of_the_full_build(geometry) -> None:
    for spec in sample(geometry):
        full = extent(geometry.house_component(spec, 0, 1.5))[0]
        medium = extent(geometry.house_component(spec, 1, 1.5))[0]
        assert abs(full[1] - medium[1]) < 0.1, (spec.kind, spec.house.trade, full[1], medium[1])


def test_the_medium_build_reaches_the_sides_and_height_of_the_full_build(geometry) -> None:
    for spec in sample(geometry):
        low_full, high_full = extent(geometry.house_component(spec, 0, 0.12))
        low_medium, high_medium = extent(geometry.house_component(spec, 1, 0.12))
        label = (spec.kind, spec.house.trade)
        assert np.abs(low_full[[0, 2]] - low_medium[[0, 2]]).max() < 1.0, label
        assert np.abs(high_full[[0, 2]] - high_medium[[0, 2]]).max() < 1.0, label
        assert abs(high_full[1] - high_medium[1]) < 1.2, label


def test_the_medium_build_keeps_the_porch(geometry) -> None:
    spec = next(s for s in geometry.town.buildings if s.house.porch and not s.house.arcade)
    bare = replace(spec, house=replace(spec.house, porch=False))
    reach = extent(geometry.house_component(spec, 1, 0.12))[1][2]
    assert reach > extent(geometry.house_component(bare, 1, 0.12))[1][2] + 0.4
