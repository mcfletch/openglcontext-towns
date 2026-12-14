"""Clear glass is written as glass a viewer sees through."""
import pytest

from openglcontext_towns.engine import MaterialCache


def test_a_material_with_alpha_is_written_that_see_through(hero_lib):
    appearance = MaterialCache(hero_lib).appearance('glass_clear')
    assert appearance.alphaMode == 'BLEND'
    assert appearance.material.transparency == pytest.approx(1.0 - hero_lib['glass_clear'].alpha)


def test_an_opaque_material_is_not(hero_lib):
    assert MaterialCache(hero_lib).appearance('oak_dark').material.transparency == 0.0
