"""The hero library bakes the artwork once and draws again what was left at the wrong size."""
from PIL import Image

from openglcontext_towns.heroes.artwork import ARTWORK, bake_artwork
from openglcontext_towns.heroes.library import hero_library
from openglcontext_towns.textures import synthetic


def test_a_picture_left_at_another_size_is_drawn_again(tmp_path):
    bake_artwork(tmp_path, 32)
    bake_artwork(tmp_path, 48)
    assert Image.open(tmp_path / 'floor_worn_diff.png').size == (48, 48)


def test_a_picture_at_its_size_is_left_alone(tmp_path):
    bake_artwork(tmp_path, 32)
    stamp = (tmp_path / 'floor_worn_diff.png').stat().st_mtime_ns
    bake_artwork(tmp_path, 32)
    assert (tmp_path / 'floor_worn_diff.png').stat().st_mtime_ns == stamp


def test_the_library_holds_every_picture_as_a_material(tmp_path):
    synthetic(tmp_path)
    library = hero_library(tmp_path, artwork_size=32)
    assert all(name in library for name in ARTWORK)
    assert library['glass_dragon'].texture == 'glass_dragon'
