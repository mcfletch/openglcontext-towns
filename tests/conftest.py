from __future__ import annotations

from pathlib import Path

import pytest

from opengl_towns.kit import kit_library
from opengl_towns.materials import MaterialLibrary
from opengl_towns.textures import synthetic


@pytest.fixture(scope='session')
def textures(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Flat stand-ins for every texture set, so no test depends on a download."""
    directory = tmp_path_factory.mktemp('textures')
    synthetic(directory)
    return directory


@pytest.fixture(scope='session')
def library(textures: Path) -> MaterialLibrary:
    return kit_library(textures)
