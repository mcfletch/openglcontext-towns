"""The squalor and darkness settings of a town: ``plans/2026-11-07-squalor-and-darkness.md``."""
from __future__ import annotations

import json

import numpy as np
import pytest

from openglcontext_towns.frame import Weathering
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.plan import TownPlan, World
from openglcontext_towns.rng import Stream
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_lod_tone import WALLS
from .test_town import small_plan


def test_a_world_has_no_squalor_or_darkness_by_default_and_holds_them_to_0_and_1() -> None:
    world = World()
    assert world.squalor == 0.0 and world.darkness == 0.0
    assert World(squalor=3.0, darkness=-1.0).grime == (1.0, 0.0)


def test_the_settings_survive_the_plan_file_and_older_files_without_them_load() -> None:
    plan = small_plan(squalor=0.6, darkness=0.9)
    again = TownPlan.from_json(plan.to_json())
    assert again.world.squalor == 0.6 and again.world.darkness == 0.9
    document = json.loads(plan.to_json())
    del document['world']['squalor'], document['world']['darkness']
    older = json.dumps(document)
    assert TownPlan.from_json(older).world.darkness == 0.0


def test_squalor_makes_a_buildings_weathering_dirtier() -> None:
    clean = Weathering(Stream(1, 'w'), age=0.5, height=8.0, size=(5, 8))
    squalid = Weathering(Stream(1, 'w'), age=0.5, height=8.0, size=(5, 8), squalor=1.0)
    assert squalid.dirt > clean.dirt and squalid.dirt <= 1.0


def tone(library, darkness: float) -> float:
    town = Town(small_plan(darkness=darkness), RollingTerrain(3, relief=4.0))
    geometry = TownGeometry(town, library)
    spec = next(b for b in town.buildings if b.house.width > 5.0)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    geometry.building(mesh, spec, 0)
    colours = np.concatenate([c.arrays()['colors'][:, :3] for name, c in mesh.chunks.items() if name.startswith(WALLS)])
    return float(colours.mean())


def test_a_dark_town_is_black_with_soot(library) -> None:
    clear, sooty = tone(library, 0.0), tone(library, 1.0)
    assert sooty <= 0.5 * clear
    assert tone(library, 0.5) == pytest.approx((clear + sooty) / 2.0, abs=0.12)       # the effect grows with the setting


def test_a_dark_towns_streets_and_ground_are_dark_in_the_tile(library) -> None:
    def ground_tone(darkness: float) -> float:
        town = Town(small_plan(darkness=darkness), RollingTerrain(3, relief=4.0))
        mesh = TownGeometry(town, library).region((-30.0, -30.0, 30.0, 30.0), (0.0, 0.0))
        wanted = [p.attributes['COLOR_0'][:, :3] for p in mesh.primitives if p.extras['material'].startswith(('ground_', 'cobble'))]
        return float(np.concatenate(wanted).mean())
    assert ground_tone(1.0) <= 0.5 * ground_tone(0.0)
