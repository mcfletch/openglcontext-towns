"""oglc-hero writes the shop, the demo offers its cameras, and the hints the plan lists are in the building."""
import subprocess
import sys
from pathlib import Path

import pytest

from openglcontext_towns.heroes.cli import HEROES
from openglcontext_towns.heroes.shop.build import VIEWS, build_shop
from openglcontext_towns.heroes.shop.plan import HINTS

DEMO = Path(__file__).resolve().parent.parent.parent / 'demos' / 'walk_shop.py'


class TestTheCommand:
    def test_the_shop_is_one_of_the_heroes(self):
        assert 'shop' in HEROES and 'tavern' in HEROES

    def test_the_demo_names_every_camera_the_file_has(self):
        done = subprocess.run([sys.executable, str(DEMO), '--help'], capture_output=True, text=True, check=True)  # noqa: S603 the project's own script
        for view in VIEWS:
            assert view.name in done.stdout
        assert '--door' in done.stdout and '--drapes' in done.stdout and 'draws or gathers' in done.stdout
        assert '--cellar' in done.stdout and '--sewer-door' in done.stdout and 'lifts and lowers the trapdoor' in done.stdout
        assert '--still' in done.stdout and 'animation' in done.stdout

    def test_the_command_offers_a_shop_without_its_motion(self):
        from openglcontext_towns.heroes import cli
        done = subprocess.run([sys.executable, '-m', cli.__name__, '--help'], capture_output=True, text=True, check=True)  # noqa: S603 the project's own module
        assert '--still' in done.stdout and 'animation' in done.stdout


@pytest.fixture(scope='module')
def shop(hero_lib):
    return build_shop(hero_lib, ground=True)


def materials(shop, name, level=0):
    return {p.extras['material'] for p in shop.models[name].levels[level].primitives}


class TestTheHints:
    def test_each_has_a_name_and_a_place_and_says_what_it_is(self):
        assert all(h.name and h.where and h.what for h in HINTS)

    def test_the_sigil_is_cut_in_the_lintel_and_again_over_the_storeroom_door(self, shop):
        assert 'door_runes' in materials(shop, 'exterior') and 'door_runes' in materials(shop, 'shop-room-shell')

    def test_the_stained_drain_and_the_scraped_hatch_are_in_the_paving(self, shop):
        used = materials(shop, 'ground')
        assert {'stain', 'steel_bright', 'iron'} <= used

    def test_the_workshop_windows_are_blackened_with_a_violet_seep_and_the_pot_glows_green(self, shop):
        used = materials(shop, 'exterior')
        assert {'glass_black', 'violet_seep', 'glow_green', 'pot_scorched', 'org_raven', 'bone'} <= used

    def test_the_odd_jar_and_the_odd_book_are_stock_in_the_shop(self, shop):
        placed = {p.name for p in shop.placements if p.is_item}
        assert {'jar_odd', 'tome_skin'} <= placed
        assert 'label_spiky' in materials(shop, 'jar_odd') and 'label_neat' in materials(shop, 'eye_jar')

    def test_the_rug_the_chest_the_hatch_and_the_stair_carry_their_marks(self, shop):
        assert 'scorch' in materials(shop, 'shop_rug')
        assert 'steel_bright' in materials(shop, 'store_chest') and 'steel_bright' in materials(shop, 'cellar-trap-east')
        assert 'stain' in materials(shop, 'storeroom-shell') and 'stain' in materials(shop, 'store_stair_gate')
