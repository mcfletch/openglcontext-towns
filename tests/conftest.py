from __future__ import annotations

from pathlib import Path

import pytest

from openglcontext_towns.kit import kit_library
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.textures import synthetic


@pytest.fixture(scope='session')
def textures(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Flat stand-ins for every texture set, so no test depends on a download."""
    directory = tmp_path_factory.mktemp('textures')
    synthetic(directory)
    return directory


@pytest.fixture(scope='session')
def library(textures: Path) -> MaterialLibrary:
    return kit_library(textures)


@pytest.fixture(scope='session')
def hero_lib(textures: Path) -> MaterialLibrary:
    """The kit's materials with the hero buildings' artwork, as flat stand-ins where the real pictures are slow to draw."""
    from openglcontext_towns.heroes.library import hero_library
    return hero_library(textures, artwork_size=64)
