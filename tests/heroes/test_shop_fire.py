"""The shop's fires: charred logs on a bed of embers that glow, and flames drawn as the engine's particles."""
import base64
import io

import numpy as np
import pytest
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.writer import write_glb
from OpenGLContext.scenegraph.particles import ParticleEmitter, sprite_source
from PIL import Image

from openglcontext_towns.elevation import emissive_path
from openglcontext_towns.heroes.furnishings_shop import shop_model
from openglcontext_towns.heroes.shop.build import build_shop
from openglcontext_towns.heroes.shop.flames import FLAMES, fire_effects, flame_sheet


@pytest.fixture(scope='module')
def fire(hero_lib):
    return shop_model(hero_lib, 'shop_fire')


def used(model, level=0):
    return {p.extras['material'] for p in model.levels[level].primitives}


class TestTheWood:
    def test_the_logs_are_charred_and_lie_on_a_bed_of_embers(self, fire):
        assert {'fire_charwood', 'fire_embers', 'iron'} <= used(fire)

    def test_no_flame_is_part_of_its_mesh(self, fire):
        assert not fire.parts
        assert not {'flame', 'fire_orange'} & used(fire)

    @pytest.mark.parametrize('name, share', [('fire_charwood', 0.03), ('fire_embers', 0.2)])
    def test_it_glows_in_places_and_is_dark_between(self, hero_lib, name, share):
        glow = np.asarray(Image.open(emissive_path(hero_lib.colour_path(hero_lib[name]))).convert('RGB'), dtype='f4') / 255.0
        lit = glow[..., 0] > 0.35
        assert share < lit.mean() < 0.75
        assert glow[lit][:, 0].mean() > glow[lit][:, 2].mean() + 0.25  # orange, not white


class TestTheFlameSheet:
    def test_it_is_four_different_flames_on_nothing(self):
        sheet = np.asarray(sprite_source(flame_sheet()), dtype='f4') / 255.0
        side = sheet.shape[0] // 2
        cells = [sheet[row * side:(row + 1) * side, column * side:(column + 1) * side] for row in range(2) for column in range(2)]
        for cell in cells:
            alpha = cell[..., 3]
            assert alpha.max() > 0.9
            for edge in (alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]):
                assert edge.max() < 0.05
        for a, b in zip(cells, cells[1:], strict=False):
            assert np.abs(a[..., 3] - b[..., 3]).mean() > 0.02

    def test_a_flame_is_wide_low_down_and_comes_to_a_tip(self):
        sheet = np.asarray(sprite_source(flame_sheet()), dtype='f4') / 255.0
        side = sheet.shape[0] // 2
        alpha = sheet[:side, :side, 3]
        width = (alpha > 0.3).sum(axis=1)
        rows = np.flatnonzero(width)
        low = width[rows[int(0.7 * len(rows))]]
        high = width[rows[int(0.12 * len(rows))]]
        assert low > 1.8 * high

    def test_it_is_small_enough_to_travel_in_the_file(self):
        assert len(base64.b64decode(flame_sheet().partition(',')[2])) < 150_000


def emitters_of(built):
    scene = loader.load_gltf(write_glb([built]))
    found, stack = [], [scene.group]
    while stack:
        node = stack.pop()
        if isinstance(node, ParticleEmitter):
            found.append(node)
        stack.extend(getattr(node, 'children', None) or [])
    return found


class TestTheEffects:
    def test_a_fire_has_flames_in_three_places_and_sparks(self):
        emitters = emitters_of(fire_effects('hearth', (0.0, 0.0, 0.0), 0.0))
        flames = [e for e in emitters if e.texture]
        assert len(flames) == len(FLAMES) == 3 and len(emitters) == 4
        for e in flames:
            assert e.upright and (e.sheetColumns, e.sheetRows) == (2, 2) and e.blending == 'additive' and e.prewarm > 0

    def test_every_flame_dies_below_the_lintel(self):
        for e in emitters_of(fire_effects('hearth', (0.0, 0.0, 0.0), 0.0)):
            for _ in range(120):
                e.simulate(1.0 / 30.0)
            highest = e.pool.position[:e.particleCount, 1].max()
            assert highest < (0.65 if e.texture else 1.0), highest

    def test_the_shop_burns_in_both_its_fireplaces(self, hero_lib):
        built = build_shop(hero_lib, ground=False)
        document = loader.load_gltf(write_glb([built.root]))
        assert len(document.hook_data['fire']) + len(document.hook_data.get('sparks', [])) == 8

    def test_building_it_twice_gives_the_same_flames(self):
        assert flame_sheet() == flame_sheet.__wrapped__()
        with Image.open(io.BytesIO(base64.b64decode(flame_sheet().partition(',')[2]))) as picture:
            assert picture.mode == 'RGBA'
