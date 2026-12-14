"""The furnisher's table of footprints, held to the models it describes."""
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.townhouse.footprints import SIZES, footprint

#: What a model may stand beyond its figure.
SLACK = 0.04


@pytest.mark.parametrize('name', sorted(SIZES))
def test_the_model_lies_inside_its_footprint(hero_lib, name):
    assert name in FURNISHINGS
    low, high = furnishing_model(hero_lib, name).bounds()
    x0, x1, z0, z1, top = SIZES[name]
    assert low[0] >= x0 - SLACK and high[0] <= x1 + SLACK, (low[0], high[0])
    assert low[2] >= z0 - SLACK and high[2] <= z1 + SLACK, (low[2], high[2])
    assert high[1] <= top + SLACK, high[1]


def test_a_quarter_turn_swaps_the_sides():
    flat, turned = footprint('bench', 0, 0, 0.0), footprint('bench', 0, 0, 1.5707963)
    assert turned.width == pytest.approx(flat.depth) and turned.depth == pytest.approx(flat.width)
