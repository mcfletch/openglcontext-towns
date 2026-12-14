"""The gate lane written as a tile set, walked, and opened from the command line."""
import json
import os

import pytest

from openglcontext_towns.herotown import cli
from openglcontext_towns.herotown.gatelane.bake import bake_gatelane
from openglcontext_towns.herotown.gatelane.walk import walk_lane
from openglcontext_towns.herotown.layout import build_layout


@pytest.fixture(scope='module')
def built(textures, tmp_path_factory):
    out = tmp_path_factory.mktemp('gatelane')
    return out, bake_gatelane(out, textures=textures, crop_size=64, tavern=False)


def test_the_tile_set_names_its_tiles_its_cameras_and_the_night_it_is_seen_in(built):
    out, costs = built
    document = json.loads((out / 'tileset.json').read_text())
    named = [child['content']['uri'] for child in document['root']['children']]
    assert named == ['tiles/%s.glb' % cost.name for cost in costs]
    assert all((out / uri).exists() for uri in named)
    assert {'gate', 'lane', 'yard', 'well', 'back', 'tavern', 'outside'} == set(json.loads((out / 'cameras.json').read_text()))
    assert {'dusk', 'light', 'fog', 'weather'} <= set(document['asset']['extras']['environment'])


def test_an_avatar_walks_from_the_gate_past_the_well_to_the_stronghold(built):
    out, _ = built
    hill = build_layout(7).site.hill
    walked = walk_lane(out, lambda x, z: float(hill.height(x, z)))
    assert walked.arrived, walked


def test_the_lane_is_viewed_with_the_effects_it_is_lit_for_and_what_is_already_set_is_kept(built, monkeypatch):
    out, _ = built
    ran = []
    monkeypatch.setattr(os, 'environ', {'OPENGLCONTEXT_BLOOM': '0'})
    monkeypatch.setattr(os, 'execv', lambda path, command: ran.append(command))
    assert cli.main(['slice-view', str(out), '--camera', 'well']) == 0
    assert os.environ['OPENGLCONTEXT_API'] == 'vulkan' and os.environ['OPENGLCONTEXT_BLOOM'] == '0'
    assert ran[0][1] == str(out / 'tileset.json') and ran[0][2].startswith('--eye=')
