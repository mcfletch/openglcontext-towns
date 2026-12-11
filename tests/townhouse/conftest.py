"""One town and the house the demonstration command builds by default, shared by the townhouse tests."""
import pytest

from opengl_towns.bin.town import sample_plan
from opengl_towns.town import Town
from opengl_towns.townhouse.choose import DEFAULT_ID


@pytest.fixture(scope='session')
def town():
    return Town(sample_plan(style='fantasy'))


@pytest.fixture(scope='session')
def spec(town):
    found = town.building(DEFAULT_ID)
    assert found is not None
    return found
