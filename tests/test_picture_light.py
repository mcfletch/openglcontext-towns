"""A picture's light becomes the emissive map of its material."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from openglcontext_towns.engine import MaterialCache, appearance_for
from openglcontext_towns.materials import Material, MaterialLibrary


def _library(tmp_path: Path, light: bool) -> MaterialLibrary:
    library = MaterialLibrary(tmp_path)
    Image.new('RGB', (8, 8), (90, 80, 70)).save(tmp_path / 'front_a_diff.png')
    if light:
        Image.new('RGB', (8, 8), (255, 150, 50)).save(tmp_path / 'front_a_emi.png')
    library.add(Material('front_a', texture='front_a', scale=1.0))
    return library


def test_a_picture_with_light_beside_it_glows_where_the_light_is(tmp_path: Path) -> None:
    library = _library(tmp_path, light=True)
    material = appearance_for(library['front_a'], MaterialCache(library)).material
    assert material.emissiveTexture is not None and tuple(material.emissiveColor) == (1.0, 1.0, 1.0)


def test_a_picture_with_no_light_does_not_glow(tmp_path: Path) -> None:
    library = _library(tmp_path, light=False)
    material = appearance_for(library['front_a'], MaterialCache(library)).material
    assert not material.emissiveTexture and not any(material.emissiveColor)
