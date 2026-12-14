"""Walking the hero town's hill with the engine's character controller: the causeway is climbed and each cliff stops the walker at its foot."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from openglcontext_towns.herotown.layout import HeroLayout, build_layout
from openglcontext_towns.herotown.town import HeroGeometry, HeroTown, hero_materials
from openglcontext_towns.herotown.walkcheck import CLIFFS, hill_scene, try_cliff, walk_up


@pytest.fixture(scope='module')
def layout() -> HeroLayout:
    return build_layout(7)


@pytest.fixture(scope='module')
def scene(textures: Path, layout: HeroLayout, tmp_path_factory: pytest.TempPathFactory) -> Any:
    library, trees = hero_materials(textures, crop_size=64)
    geometry = HeroGeometry(HeroTown(layout), library, trees)
    return hill_scene(geometry, tmp_path_factory.mktemp('hill'))


def test_a_walker_climbs_from_the_gate_to_the_tavern_gate(scene: Any, layout: HeroLayout) -> None:
    walked = walk_up(scene, layout, lambda x, z: float(layout.site.terrain.height(x, z)))
    assert walked.arrived, walked
    assert walked.reached[1] > layout.site.top - 0.5


@pytest.mark.parametrize('face', sorted(CLIFFS))
def test_a_cliff_stops_the_walker_at_its_foot(scene: Any, layout: HeroLayout, face: str) -> None:
    walked = try_cliff(scene, layout, lambda x, z: float(layout.site.terrain.height(x, z)), face)
    assert not walked.arrived
    assert walked.reached[1] < layout.site.top - 4.0
