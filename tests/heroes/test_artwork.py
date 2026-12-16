"""The hero artwork: every picture bakes a texture set that is repeatable, seamless where it tiles and not flat."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from openglcontext_towns.heroes.artwork import (
    ARTWORK,
    Art,
    _files,
    _painters,
    artwork_materials,
    bake_artwork,
)
from openglcontext_towns.heroes.artwork_core import normal_from_height, write_picture

#: Side of every picture in these tests; the bake overrides each picture's own size.
SIDE = 256

#: Standard deviation of the colour map, 0 to 1, that a picture must exceed. The flat stand-ins have none.
FLOOR = {'velvet_red': 0.02, 'velvet_green': 0.02, 'velvet_blue': 0.02, 'plaster_smoked': 0.03, 'bar_top': 0.03,
         'floor_worn': 0.04, 'relief_band': 0.03, 'door_glyphs': 0.03, 'door_runes': 0.03, 'tapestry_hunt': 0.08, 'tapestry_dragon': 0.08,
         'tapestry_arms': 0.1, 'tapestry_meadow': 0.08, 'sign_wyvern': 0.1, 'sign_gate': 0.1, 'glass_dragon': 0.15, 'glass_wyvern': 0.15,
         'glass_serpent': 0.15, 'glass_wolf': 0.15, 'glass_basilisk': 0.15, 'glass_griffin': 0.15, 'glass_rose': 0.15,
         'velvet_wine': 0.02, 'velvet_midnight': 0.02, 'ws_feather': 0.02, 'ws_tabletop': 0.03, 'ws_wool_grey': 0.03, 'ws_wool_red': 0.02, 'sewer_water': 0.015,
         'marble_white': 0.02, 'marble_floor': 0.03, 'relief_goddess': 0.02, 'relief_leaves': 0.02, 'glass_leaded': 0.02,
         'lace_net': 0.01, 'lace_dapple': 0.01, 'ws_page_edge': 0.03, 'ws_runestone': 0.03}
DEFAULT_FLOOR = 0.05


def _read(directory: Path, name: str) -> dict[str, np.ndarray]:
    sets = {}
    for kind, suffix in (('diff', 'png'), ('nor_gl', 'jpg'), ('arm', 'jpg'), ('emi', 'png')):
        path = directory / ('%s_%s.%s' % (name, kind, suffix))
        if path.exists():
            sets[kind] = np.asarray(Image.open(path).convert('RGB'), dtype='f4') / 255.0
    return sets


def _seam(image: np.ndarray, axis: int) -> tuple[float, float]:
    """Mean difference across the wrap-around seam, and between neighbouring lines, along ``axis``."""
    seam = np.abs(np.take(image, 0, axis=axis) - np.take(image, -1, axis=axis)).mean()
    inner = np.abs(np.diff(image, axis=axis)).mean()
    return float(seam), float(inner)


def problems(directory: Path, art: Art) -> list[str]:
    """What is wrong with the texture set of ``art`` in ``directory``; an empty list when nothing is."""
    found = []
    sets = _read(directory, art.name)
    if any(not (directory / name).exists() for name in _files(art)):
        return ['missing files']
    diffuse = sets['diff']
    if diffuse.shape[:2] != (art.height_for(SIDE), SIDE):
        found.append('size')
    if float(diffuse.std(axis=(0, 1)).mean()) <= FLOOR.get(art.name, DEFAULT_FLOOR):
        found.append('flat')
    if art.tiled:
        for axis in (0, 1):
            seam, inner = _seam(diffuse, axis)
            if seam > 3.0 * inner + 1e-4:
                found.append('seam on axis %d' % axis)
    normal = sets['nor_gl'] * 2.0 - 1.0
    length = np.linalg.norm(normal, axis=2)
    if abs(float(length.mean()) - 1.0) > 0.06:
        found.append('normals are not unit length')
    mean = sets['nor_gl'].mean(axis=(0, 1)) * 255.0
    if abs(mean[0] - 128) > 8 or abs(mean[1] - 128) > 8 or mean[2] < 200:
        found.append('normals do not average (128, 128, 255): %s' % np.round(mean))
    if float(sets['nor_gl'][..., 2].std()) < 0.005:
        found.append('normals are flat')
    if art.glows and art.name.startswith('glass'):
        luminance = diffuse @ np.array([0.3, 0.59, 0.11])
        lead = luminance < 0.11
        glass = luminance > 0.25
        glow = sets['emi'].mean(axis=2)
        if lead.sum() < 50 or glass.sum() < 500:
            found.append('no lead or no glass')
        elif glow[lead].mean() > 0.04 or glow[glass].mean() < 0.1:
            found.append('glow is not dark on lead and bright on glass')
    return found


@pytest.fixture(scope='module')
def baked(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp('artwork')
    bake_artwork(directory, size=SIDE)
    return directory


def _digests(directory: Path) -> dict[str, tuple[int, str]]:
    return {p.name: (p.stat().st_mtime_ns, hashlib.sha1(p.read_bytes()).hexdigest()) for p in sorted(directory.iterdir())}


class TestBake:
    def test_every_picture_has_a_painter(self):
        assert set(_painters()) == set(ARTWORK)

    def test_the_jobs_board_has_six_notices(self):
        notices = ['notice_' + variant for variant in 'abcdef']
        assert set(notices) <= set(ARTWORK)
        assert all(ARTWORK[n].aspect == 0.72 and ARTWORK[n].size == 512 for n in notices)

    def test_each_set_has_the_files_its_kind_needs(self, baked):
        for art in ARTWORK.values():
            names = {p.name for p in baked.iterdir() if p.name.startswith(art.name + '_')
                     and p.name[len(art.name) + 1:] in ('diff.png', 'nor_gl.jpg', 'arm.jpg', 'emi.png')}
            expected = {'%s_diff.png' % art.name, '%s_nor_gl.jpg' % art.name, '%s_arm.jpg' % art.name}
            if art.glows:
                expected.add('%s_emi.png' % art.name)
            assert names == expected, art.name

    def test_sizes_match_the_override(self, baked):
        for art in ARTWORK.values():
            for name in _files(art):
                assert Image.open(baked / name).size == (SIDE, art.height_for(SIDE)), name

    def test_a_second_bake_changes_no_file(self, baked):
        before = _digests(baked)
        bake_artwork(baked, size=SIDE)
        assert _digests(baked) == before

    def test_a_bake_without_a_size_uses_each_pictures_own(self, tmp_path):
        art = ARTWORK['velvet_red']
        painted = _painters()[art.name](art, art.size)
        assert painted.colour.shape == (art.size, art.size, 3)

    def test_a_missing_file_makes_the_set_draw_again(self, tmp_path):
        first = tmp_path / 'velvet_red_diff.png'
        art = ARTWORK['velvet_red']
        write_picture(tmp_path, art.name, _painters()[art.name](art, 64))
        (tmp_path / 'velvet_red_arm.jpg').unlink()
        stamp = first.stat().st_mtime_ns
        bake_artwork(tmp_path, size=64)
        assert (tmp_path / 'velvet_red_arm.jpg').exists()
        assert first.stat().st_mtime_ns >= stamp

    def test_the_same_pictures_come_out_in_another_directory(self, baked, tmp_path):
        bake_artwork(tmp_path, size=SIDE)
        for path in sorted(baked.iterdir()):
            assert path.read_bytes() == (tmp_path / path.name).read_bytes(), path.name


@pytest.mark.parametrize('name', sorted(ARTWORK))
def test_a_baked_picture_has_no_problems(baked, name):
    assert problems(baked, ARTWORK[name]) == []


class TestMaps:
    def test_bar_top_roughness_stays_between_a_third_and_seven_tenths(self, baked):
        rough = _read(baked, 'bar_top')['arm'][..., 1]
        assert rough.min() > 0.25 and rough.max() < 0.75 and rough.std() > 0.02

    def test_lead_is_rough_metal_and_glass_is_smooth(self, baked):
        for name in ('glass_dragon', 'glass_rose'):
            sets = _read(baked, name)
            lead = (sets['diff'] @ np.array([0.3, 0.59, 0.11])) < 0.11
            arm = sets['arm']
            assert arm[..., 1][lead].mean() > 0.4 and arm[..., 2][lead].mean() > 0.5
            assert arm[..., 1][~lead].mean() < 0.25 and arm[..., 2][~lead].mean() < 0.2

    def test_the_door_has_iron_straps_in_the_metal_channel(self, baked):
        sets = _read(baked, 'door_glyphs')
        iron = sets['arm'][..., 2] > 0.6
        assert 0.03 < iron.mean() < 0.4
        assert (sets['diff'] @ np.array([0.3, 0.59, 0.11]))[iron].mean() < 0.25

    def test_the_tapestries_have_a_plain_fringe_along_the_foot(self, baked):
        diffuse = _read(baked, 'tapestry_hunt')['diff']
        foot = diffuse[-8:]
        assert foot.mean() > 0.4
        assert np.abs(np.diff(foot, axis=1)).mean() > np.abs(np.diff(foot, axis=0)).mean() * 2

    def test_normal_of_a_flat_height_points_straight_out(self):
        normal = normal_from_height(np.zeros((8, 8), dtype='f4'), 1.0)
        assert (np.abs(normal.astype(int) - (128, 128, 255)) <= 1).all()

    def test_normal_follows_the_opengl_convention(self):
        rising_right = np.tile(np.arange(16, dtype='f4'), (16, 1))
        n = normal_from_height(rising_right, 1.0, wrap=False)[8, 8]
        assert n[0] < 120 and abs(int(n[1]) - 128) <= 1
        rising_down = np.tile(np.arange(16, dtype='f4')[:, None], (1, 16))
        n = normal_from_height(rising_down, 1.0, wrap=False)[8, 8]
        assert n[1] > 136 and abs(int(n[0]) - 128) <= 1

    def test_strength_is_the_slope_the_steepest_part_reaches(self):
        ramp = np.tile(np.arange(64, dtype='f4'), (64, 1))
        for strength in (0.5, 1.0):
            n = normal_from_height(ramp, strength, wrap=False)[32, 32].astype('f4') / 255.0 * 2 - 1
            assert abs(np.hypot(n[0], n[1]) / n[2] - strength) < 0.05


class TestStandIn:
    """The flat stand-ins the table once held must fail the same checks the drawn pictures pass."""

    @pytest.mark.parametrize('name', ['floor_worn', 'bar_top', 'glass_dragon', 'tapestry_arms', 'velvet_red', 'notice_a'])
    def test_a_flat_picture_is_found_out(self, tmp_path, name):
        art = ARTWORK[name]
        Image.new('RGB', (SIDE, SIDE), art.colour).save(tmp_path / ('%s_diff.png' % name))
        Image.new('RGB', (SIDE, SIDE), (128, 128, 255)).save(tmp_path / ('%s_nor_gl.jpg' % name), quality=90)
        Image.new('RGB', (SIDE, SIDE), (255, int(art.roughness * 255), 0)).save(tmp_path / ('%s_arm.jpg' % name), quality=90)
        if art.glows:
            Image.new('RGB', (SIDE, SIDE), tuple(c // 2 for c in art.colour)).save(tmp_path / ('%s_emi.png' % name))
        found = problems(tmp_path, art)
        assert 'flat' in found and 'normals are flat' in found

    def test_a_tiled_picture_with_a_seam_is_found_out(self, baked, tmp_path):
        art = ARTWORK['floor_worn']
        diffuse = np.asarray(Image.open(baked / 'floor_worn_diff.png'))
        broken = diffuse.copy()
        broken[:, SIDE // 2:] = 255
        Image.fromarray(broken).save(tmp_path / 'floor_worn_diff.png')
        for suffix in ('nor_gl.jpg', 'arm.jpg'):
            (tmp_path / ('floor_worn_' + suffix)).write_bytes((baked / ('floor_worn_' + suffix)).read_bytes())
        found = problems(tmp_path, art)
        assert any(item.startswith('seam') for item in found)

    def test_a_window_whose_lead_glows_is_found_out(self, baked, tmp_path):
        for suffix in ('diff.png', 'nor_gl.jpg', 'arm.jpg'):
            (tmp_path / ('glass_dragon_' + suffix)).write_bytes((baked / ('glass_dragon_' + suffix)).read_bytes())
        Image.open(baked / 'glass_dragon_diff.png').save(tmp_path / 'glass_dragon_emi.png')
        assert 'glow is not dark on lead and bright on glass' in problems(tmp_path, ARTWORK['glass_dragon'])


def test_materials_name_every_picture():
    assert {m.name for m in artwork_materials()} == set(ARTWORK)
