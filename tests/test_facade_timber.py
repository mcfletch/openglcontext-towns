"""The painted facade of the medium build has the timber colour of the full build."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from openglcontext_towns.facades import TIMBERS, draw_bay
from openglcontext_towns.frame import Frame
from openglcontext_towns.house import HouseSpec, build_massing
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream


def materials_of(library, spec: HouseSpec) -> set[str]:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    build_massing(frame, spec, Stream(1, 'timber'))
    return set(mesh.chunks)


@pytest.mark.parametrize('timber, suffix', [('oak_dark', ''), ('oak_red', '_red'), ('oak_mid', '_mid')])
def test_the_painted_facade_takes_the_timber_of_the_house(library, timber: str, suffix: str) -> None:
    names = materials_of(library, HouseSpec(timber=timber, plaster='plaster_cream', facade='timber', ground='plaster', style=('panel', 'close', 'grid')))
    assert 'facade_cream_panel%s' % suffix in names and 'wall_cream_close%s' % suffix in names


def test_a_timber_the_kit_has_no_picture_for_takes_the_default(library) -> None:
    names = materials_of(library, HouseSpec(timber='oak_weathered', plaster='plaster_cream', facade='timber', ground='plaster'))
    assert 'facade_cream_panel' in names


def test_the_bay_is_drawn_in_the_timber_colour() -> None:
    for name, colour in TIMBERS.items():
        image = np.asarray(draw_bay((226, 222, 210), window=False, seed=1, beam=colour), dtype='f8')
        post = image[100:120, 4:14].reshape(-1, 3).mean(axis=0)                  # the post at the left of the bay
        assert np.abs(post - np.array(colour)).max() < 25.0, (name, post, colour)


def test_every_timber_has_a_picture_for_every_tone_and_style(library) -> None:
    from openglcontext_towns.facades import STYLES, TONES
    for tone in TONES:
        for style in STYLES:
            for suffix in ('', '_red', '_mid'):
                assert 'facade_%s_%s%s' % (tone, style, suffix) in library._materials
                assert 'wall_%s_%s%s' % (tone, style, suffix) in library._materials


def test_the_pictures_differ_by_timber(tmp_path) -> None:
    from openglcontext_towns.facades import bake_facades
    bake_facades(tmp_path)
    a = np.asarray(Image.open(tmp_path / 'wall_cream_panel_diff.png'), dtype='f8')
    b = np.asarray(Image.open(tmp_path / 'wall_cream_panel_red_diff.png'), dtype='f8')
    assert np.abs(a - b).mean() > 1.0


def extent(library, spec: HouseSpec, material: str) -> tuple[float, float]:
    """The lowest and highest point of ``material`` in the medium build of ``spec``, or (0, 0) where it has none."""
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    build_massing(frame, spec, Stream(1, 'timber'))
    if material not in mesh.chunks:
        return 0.0, 0.0
    y = mesh.chunks[material].arrays()['positions'][:, 1]
    return float(y.min()), float(y.max())


BARE = {'chimney': 'none', 'dormers': 0, 'foundation': 0.0}


def test_a_plain_plaster_house_over_a_stone_ground_floor_is_not_painted_with_timber(library) -> None:
    """The full build has stone below and flat plaster above; a timber-framed picture on its medium build is another house."""
    spec = HouseSpec(facade='plaster', ground='stone', plaster='plaster_cream', stone='stone_warm', **BARE)
    names = materials_of(library, spec)
    assert not {n for n in names if n.startswith(('facade_', 'wall_'))}
    low, high = extent(library, spec, 'stone_warm')
    assert low == 0.0 and abs(high - spec.storeys[0]) < 0.1                    # stone to the top of the ground floor and no further
    low, high = extent(library, spec, 'plaster_cream')
    assert abs(low - spec.storeys[0]) < 0.1                                    # plaster from there up


def test_a_timber_house_keeps_a_stone_ground_floor(library) -> None:
    spec = HouseSpec(facade='timber', ground='stone', plaster='plaster_cream', stone='stone_warm', **BARE)
    low, high = extent(library, spec, 'stone_warm')
    assert low == 0.0 and abs(high - spec.storeys[0]) < 0.1
    assert any(n.startswith('facade_cream') for n in materials_of(library, spec))


def test_stone_storeys_are_stone_in_the_medium_build_as_in_the_full_one(library) -> None:
    spec = HouseSpec(facade='plaster', ground='plaster', stone_storeys=2, plaster='plaster_cream', stone='stone_warm', **BARE)
    low, high = extent(library, spec, 'stone_warm')
    assert low == 0.0 and abs(high - (spec.storeys[0] + spec.storeys[1])) < 0.1
