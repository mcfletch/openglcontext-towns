"""What the hero town hangs across a lane: wards on a rope, not festival flags."""
from pathlib import Path

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.herotown.layout import build_layout
from openglcontext_towns.herotown.town import HeroGeometry, HeroTown, hero_materials
from openglcontext_towns.landmarks import bunting, warding_line
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream



@pytest.fixture(scope='module')
def geometry(textures: Path) -> HeroGeometry:
    library, trees = hero_materials(textures, crop_size=64)
    return HeroGeometry(HeroTown(build_layout(7)), library, trees)

FLAGS = {'flower_red', 'flower_yellow', 'awning_blue', 'awning_green', 'flower_pink'}


def _materials(geometry, hang) -> set[str]:
    mesh = MeshBuilder(geometry._materials, cell=1.0)
    hang(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None), np.array([0.0, 4.0, 0.0]), np.array([7.0, 4.2, 0.0]), Stream(3, 'wards'))
    return set(mesh.chunks)


def test_the_hero_town_strings_wards_across_a_lane(geometry) -> None:
    used = _materials(geometry, geometry.string_across)
    assert used and not used & FLAGS
    assert {'rope', 'iron'} <= used


def test_the_festival_bunting_of_the_kit_is_still_flags(geometry) -> None:
    assert _materials(geometry, bunting) & FLAGS


def test_a_ward_line_is_a_rope_with_things_tied_to_it(geometry) -> None:
    assert len(_materials(geometry, warding_line)) >= 4
