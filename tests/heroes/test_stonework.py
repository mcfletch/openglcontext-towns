"""The tower's fieldstone: its texture set, one stone size on every surface, and what the relief costs."""
import io
import json
import math

import numpy as np
import pytest
from PIL import Image

from openglcontext_towns import textures as kit_textures
from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import arc_gap, niche, reveal, ring_face
from openglcontext_towns.heroes.stonework import STONE, TILE, bake_stone
from openglcontext_towns.heroes.tavern import inside, tower
from openglcontext_towns.heroes.tavern.build import build_tavern
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

STONES = ('fieldstone', 'fieldstone_sooted')


def source(directory, name, size, *, colour=(150, 140, 128), ao=255, normal=(128, 128, 255)):
    """A photographed set of one flat colour."""
    for kind, value in (('diff', colour), ('nor_gl', normal), ('arm', (ao, 200, 0))):
        Image.new('RGB', (size, size), value).save(directory / ('%s_%s.jpg' % (name, kind)), quality=95, subsampling=0)


def baked(directory, kind):
    suffix = {'diff': 'jpg', 'nor_gl': 'jpg', 'arm': 'jpg'}[kind]
    return np.asarray(Image.open(directory / ('%s_%s.%s' % (STONE, kind, suffix))).convert('RGB'), dtype='f4') / 255.0


class TestTheTextureSet:
    def test_both_stone_materials_draw_one_set_at_one_scale(self, hero_lib):
        clean, sooted = (hero_lib[name] for name in STONES)
        assert clean.texture == sooted.texture == STONE
        assert clean.scale == sooted.scale == TILE == 2.0
        assert all(s < c for s, c in zip(sooted.tint, clean.tint))

    def test_the_set_is_stored_under_a_name_of_its_own(self):
        assert STONE not in STONES

    def test_it_is_baked_from_the_large_photograph_at_a_thousand_pixels_to_the_metre(self, tmp_path):
        source(tmp_path, 'stone_wall', 64)
        source(tmp_path, 'stone_wall_2k', 2048)
        bake_stone(tmp_path)
        assert Image.open(tmp_path / (STONE + '_diff.jpg')).size[0] / TILE >= 1000

    def test_the_small_photograph_serves_where_the_large_one_has_not_been_fetched(self, tmp_path):
        source(tmp_path, 'stone_wall', 64)
        bake_stone(tmp_path)
        assert Image.open(tmp_path / (STONE + '_diff.jpg')).size == (64, 64)

    def test_a_larger_photograph_is_baked_when_it_arrives(self, tmp_path):
        source(tmp_path, 'stone_wall', 64)
        bake_stone(tmp_path)
        source(tmp_path, 'stone_wall_2k', 128)
        bake_stone(tmp_path)
        assert Image.open(tmp_path / (STONE + '_diff.jpg')).size == (128, 128)

    def test_a_baked_set_is_left_alone(self, tmp_path):
        source(tmp_path, 'stone_wall', 64)
        bake_stone(tmp_path)
        stamp = (tmp_path / (STONE + '_diff.jpg')).stat().st_mtime_ns
        bake_stone(tmp_path)
        assert (tmp_path / (STONE + '_diff.jpg')).stat().st_mtime_ns == stamp

    def test_the_colour_of_a_gaudy_stone_is_muted(self, tmp_path):
        source(tmp_path, 'stone_wall', 64, colour=(210, 150, 60))
        bake_stone(tmp_path)
        mean = baked(tmp_path, 'diff').mean(axis=(0, 1))
        assert (mean.max() - mean.min()) / mean.max() < 0.45

    def test_the_joints_are_darker_than_the_faces(self, tmp_path):
        levels = {}
        for ao in (255, 80):
            source(tmp_path, 'stone_wall', 64, ao=ao)
            (tmp_path / (STONE + '_diff.jpg')).unlink(missing_ok=True)
            bake_stone(tmp_path)
            levels[ao] = (baked(tmp_path, 'diff').mean(), baked(tmp_path, 'arm')[..., 0].mean())
        assert levels[80][0] < 0.85 * levels[255][0]
        assert levels[80][1] < 80 / 255

    def test_the_normal_map_is_the_photograph_s(self, tmp_path):
        source(tmp_path, 'stone_wall', 64, normal=(166, 128, 242))
        bake_stone(tmp_path)
        assert (tmp_path / (STONE + '_nor_gl.jpg')).read_bytes() == (tmp_path / 'stone_wall_nor_gl.jpg').read_bytes()

    def test_the_stone_is_rough_all_over(self, tmp_path):
        source(tmp_path, 'stone_wall', 64)
        Image.new('RGB', (64, 64), (255, 40, 0)).save(tmp_path / 'stone_wall_arm.jpg', quality=95, subsampling=0)
        bake_stone(tmp_path)
        assert baked(tmp_path, 'arm')[..., 1].min() > 0.72

    def test_a_missing_photograph_says_how_to_get_it(self, tmp_path):
        with pytest.raises(FileNotFoundError, match='oglc-towns-textures'):
            bake_stone(tmp_path)


def test_the_fetch_brings_the_large_photograph_of_the_stone(tmp_path, monkeypatch):
    asked = []

    def urlopen(request, timeout=0):
        url = request.full_url
        asked.append(url)
        if url.startswith(kit_textures.API):
            files = {kind: {size: {'jpg': {'url': 'https://example.invalid/%s_%s_%s' % (url.rsplit('/', 1)[1], kind, size)}}
                            for size in ('1k', '2k')} for kind in kit_textures.MAPS}
            return io.BytesIO(json.dumps(files).encode())
        return io.BytesIO(url.encode())

    monkeypatch.setattr(kit_textures.urllib.request, 'urlopen', urlopen)
    assert kit_textures.fetch(tmp_path, ('stone_wall',)) == []
    for suffix in kit_textures.MAPS.values():
        assert (tmp_path / ('stone_wall_%s.jpg' % suffix)).read_bytes().endswith(b'_1k')
        assert (tmp_path / ('stone_wall_2k_%s.jpg' % suffix)).read_bytes().endswith(b'_2k')


# ---------------------------------------------------------------- one stone size everywhere


@pytest.fixture
def frame(hero_lib):
    mesh = MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=50.0)
    return Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)


def metres_per_tile(positions, uvs, indices):
    """For every triangle, its area and the metres one texture tile spans along the two directions it is stretched most and least."""
    p, t = positions[indices.reshape(-1, 3)], uvs[indices.reshape(-1, 3)]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = np.linalg.norm(np.cross(e1, e2), axis=1) / 2.0
    keep = area > 1e-5
    e1, e2, t, area = e1[keep], e2[keep], t[keep], area[keep]
    # coordinates of the edges in an orthonormal basis of the triangle's plane
    x = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    y = e2 - x * np.sum(e2 * x, axis=1, keepdims=True)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    world = np.stack([np.stack([np.sum(e1 * x, 1), np.sum(e2 * x, 1)], 1), np.stack([np.sum(e1 * y, 1), np.sum(e2 * y, 1)], 1)], 1)
    uv = np.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]], axis=2)
    singular = np.linalg.svd(uv @ np.linalg.inv(world), compute_uv=False)
    return area, 1.0 / np.maximum(singular, 1e-9)


def batch_arrays(mesh, material):
    chunk = mesh.chunks[material]
    return np.concatenate(chunk.positions), np.concatenate(chunk.uvs), np.concatenate(chunk.indices)


def assert_one_scale(mesh, material, tolerance=0.04):
    _area, tiles = metres_per_tile(*batch_arrays(mesh, material))
    assert tiles.min() > TILE * (1 - tolerance) and tiles.max() < TILE * (1 + tolerance), (tiles.min(), tiles.max())


class TestOneStoneSize:
    def test_a_round_wall(self, frame):
        ring_face(frame, 'fieldstone', 9.5, 9.5, 0.0, 4.0, outward=False, step=math.radians(3))
        assert_one_scale(frame.mesh, 'fieldstone')

    def test_the_sides_and_back_of_an_alcove(self, frame):
        niche(frame, 0.5, 9.4, 1.9, 1.75, 0.0, 2.25, side='fieldstone', back='fieldstone', floor='floor_worn', ceiling='oak_dark',
              slit=(0.6, 0.8, 2.0))
        assert_one_scale(frame.mesh, 'fieldstone')

    def test_the_splay_of_an_opening(self, frame):
        reveal(frame, 'fieldstone', arc_gap(0.7, 0.2, 11.0, 1.2, 2.0), 11.0, arc_gap(0.7, 0.9, 9.5, 0.9, 2.2), 9.5)
        assert_one_scale(frame.mesh, 'fieldstone', 0.08)

    def test_the_courses_run_level_on_the_cheeks_of_an_opening(self, frame):
        reveal(frame, 'fieldstone', arc_gap(0.0, 1.0, 11.0, 0.0, 2.0), 11.0, arc_gap(0.0, 1.0, 9.5, 0.0, 2.0), 9.5)
        positions, uvs, indices = batch_arrays(frame.mesh, 'fieldstone')
        corner = positions[indices.reshape(-1, 3)]
        normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        cheek = np.unique(indices.reshape(-1, 3)[np.abs(normal[:, 1]) < 1e-6])
        assert len(cheek) == 8
        assert np.allclose(uvs[cheek, 1], -positions[cheek, 1] / TILE)

    def test_the_splay_of_an_alcove_s_arrow_slit_is_the_alcove_s_stone(self, frame):
        plan = TavernPlan()
        alcove = plan.alcoves()[0]
        tower._alcove_slit(frame, plan, alcove, plan.outer_radius(1.5))
        far = tower.alcove_back(plan, alcove)
        stone = batch_arrays(frame.mesh, 'fieldstone_sooted')[0]
        assert np.hypot(stone[:, 0], stone[:, 2]).min() == pytest.approx(far - tower.PROUD, abs=0.02)
        dressed = batch_arrays(frame.mesh, 'stone_warm')[0]
        assert np.hypot(dressed[:, 0], dressed[:, 2]).min() > far + 0.2

    def test_the_passages_through_the_wall_are_the_wall_s_stone(self, frame):
        inside._door_passage(frame, TavernPlan())
        assert 'fieldstone' in frame.mesh.chunks and 'stone_warm' not in frame.mesh.chunks

    def test_the_stair_in_the_wall_is_the_wall_s_stone(self, frame):
        inside.build_mural_stair(frame, TavernPlan())
        assert 'fieldstone_sooted' in frame.mesh.chunks and 'stone_warm' not in frame.mesh.chunks

    def test_the_front_doorway_is_the_wall_s_stone_on_the_room_side_of_the_door(self, frame):
        plan = TavernPlan()
        tower.portal(frame, plan, Stream(7, 'ext'))
        stone = batch_arrays(frame.mesh, 'fieldstone')[0]
        assert np.hypot(stone[:, 0], stone[:, 2]).min() == pytest.approx(plan.r_in, abs=0.03)
        dressed = batch_arrays(frame.mesh, 'stone_warm')[0]
        assert np.hypot(dressed[:, 0], dressed[:, 2]).min() > plan.r_in + 1.0


# ---------------------------------------------------------------- the whole building


@pytest.fixture(scope='module')
def tavern(hero_lib):
    return build_tavern(hero_lib, ground=False)


def models_of(tavern, part):
    """The models of the tavern's ``'interior'``, which is one for each area with walls of its own, or its ``'exterior'``."""
    return [model for name, model in tavern.models.items() if name == part or name.startswith(part + '-')]


def triangles_of(tavern, part, level):
    return sum(model.triangles(level) for model in models_of(tavern, part))


class TestInTheTavern:
    @pytest.mark.parametrize('part', ['interior', 'exterior'])
    def test_the_stones_are_one_size_on_every_wall(self, tavern, part):
        areas, sizes = [], []
        for primitive in [p for model in models_of(tavern, part) for p in model.levels[0].primitives]:
            if primitive.extras['material'] in STONES:
                a, s = metres_per_tile(primitive.attributes['POSITION'], primitive.attributes['TEXCOORD_0'], primitive.indices)
                areas.append(a)
                sizes.append(s)
        area, size = np.concatenate(areas), np.concatenate(sizes)
        # relief tilts a stone's flanks, which spreads the picture over more surface; weathering bends the walls a little
        good = (size[:, 0] < TILE * 1.15) & (size[:, 1] > TILE * 0.6)
        assert area[good].sum() > 0.97 * area.sum(), area[good].sum() / area.sum()

    def test_the_relief_stays_within_its_triangle_budgets(self, tavern):
        assert triangles_of(tavern, 'interior', 0) < 280_000
        assert triangles_of(tavern, 'exterior', 0) < 140_000

    def test_the_distant_levels_have_flat_walls(self, tavern):
        assert triangles_of(tavern, 'interior', 1) < 45_000
        assert triangles_of(tavern, 'exterior', 1) < 32_000

    def test_the_walls_up_close_are_in_relief(self, tavern):
        primitives = [p for model in models_of(tavern, 'interior') for p in model.levels[0].primitives]
        count = sum(len(p.indices) // 3 for p in primitives if p.extras['material'] in STONES)
        assert count > 60_000
