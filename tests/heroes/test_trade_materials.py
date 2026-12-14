"""The trades' drawn surfaces and materials."""
import numpy as np
import pytest
from PIL import Image

from openglcontext_towns.heroes.trades.materials import (
    DYES,
    GLAZES,
    SETS,
    bake_trade_textures,
    trade_materials,
)


@pytest.fixture(scope='module')
def baked(tmp_path_factory):
    from openglcontext_towns.textures import synthetic
    directory = tmp_path_factory.mktemp('trade_textures')
    synthetic(directory)
    bake_trade_textures(directory)
    return directory


def test_every_set_is_written_as_three_maps(baked):
    for name in SETS:
        for kind in ('diff', 'nor_gl', 'arm'):
            assert (baked / ('%s_%s.jpg' % (name, kind))).exists(), (name, kind)


def test_a_second_bake_leaves_the_files_alone(baked):
    stamps = {p: p.stat().st_mtime_ns for p in baked.glob('trade_*')}
    bake_trade_textures(baked)
    assert stamps == {p: p.stat().st_mtime_ns for p in baked.glob('trade_*')}


def test_a_bake_is_the_same_every_time(baked, tmp_path):
    from openglcontext_towns.textures import synthetic
    synthetic(tmp_path)
    bake_trade_textures(tmp_path)
    for name in ('trade_weave', 'trade_crust', 'trade_wicker'):
        assert (tmp_path / ('%s_diff.jpg' % name)).read_bytes() == (baked / ('%s_diff.jpg' % name)).read_bytes()


@pytest.mark.parametrize('name', sorted(SETS))
def test_a_picture_has_texture_not_a_flat_colour(baked, name):
    pixels = np.asarray(Image.open(baked / ('%s_diff.jpg' % name)).convert('L'), dtype='f4')
    if name == 'trade_ash':
        pytest.skip('graded from the oak photograph, which the stand-ins here are not')
    assert pixels.std() > (2.0 if name == 'trade_coal' else 8.0), pixels.std()


@pytest.mark.parametrize('name', sorted(SETS))
def test_a_picture_tiles_without_a_seam(baked, name):
    """The step across the wrap-around edge, in each direction, is no larger than the largest step between two columns inside the picture."""
    if name == 'trade_ash':
        pytest.skip('graded from the oak photograph, which the stand-ins here are not')
    pixels = np.asarray(Image.open(baked / ('%s_diff.jpg' % name)).convert('L'), dtype='f4')
    for axis in (0, 1):
        steps = np.abs(np.diff(pixels, axis=axis)).mean(axis=1 - axis)
        seam = np.abs(np.take(pixels, 0, axis=axis) - np.take(pixels, -1, axis=axis)).mean()
        assert seam <= steps.max() * 1.05 + 1.0, (axis, seam, steps.max())


def test_every_material_has_a_name_once():
    names = [m.name for m in trade_materials()]
    assert len(names) == len(set(names))


def test_a_cloth_for_each_dye_and_a_glaze_for_each_glaze():
    names = {m.name for m in trade_materials()}
    assert {'cloth_' + d for d in DYES} <= names and set(GLAZES) <= names


def test_a_textured_material_names_a_set_that_is_drawn_or_in_the_kit():
    for material in trade_materials():
        if material.texture is not None:
            assert material.texture in SETS or material.texture == 'castle_brick_07', material.name


def test_a_cloth_is_double_sided_and_a_glaze_is_not_metal():
    by_name = {m.name: m for m in trade_materials()}
    assert by_name['cloth_madder'].double_sided and by_name['glaze_green'].plain_metallic == 0.0
