"""The clump trees' leaf and grass materials are as bright as the fir's, so no species draws as a black silhouette."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from openglcontext_towns.herotown.trees import HeroTrees
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.trees import trees_directory

pytestmark = pytest.mark.skipif(trees_directory() is None, reason='the forest demo assets are not installed')


def _brightness(library: MaterialLibrary, name: str) -> float:
    """Mean of the red, green and blue of the opaque pixels of material ``name``'s picture, times its tint, on a 0 to 255 scale."""
    material = library[name]
    picture = np.asarray(Image.open(library.textures / (material.texture + '_diff.png')).convert('RGBA'), dtype='f8')
    opaque = picture[..., 3] > 128
    return float(picture[opaque][:, :3].mean() * np.mean(material.tint))


def test_every_leaf_and_grass_material_is_at_least_as_bright_as_a_dark_fir(tmp_path: Path) -> None:
    library = MaterialLibrary(tmp_path)
    trees = HeroTrees(library)
    names = [n for n in library._materials if n.endswith('_leaves')] + trees.cards
    assert names
    fir = _brightness(library, 'hero_fir_leaves')
    for name in names:
        assert _brightness(library, name) >= 0.8 * fir, name
