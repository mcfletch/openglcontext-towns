"""The gate lane written as a tile set, walked, and opened from the command line."""
import json
import os
import struct

import pytest

from openglcontext_towns.herotown import cli
from openglcontext_towns.herotown.gatelane.bake import _tavern, bake_gatelane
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
    assert {'gate', 'lane', 'yard', 'well', 'back', 'tavern', 'hearth', 'outside', 'ring', 'round', 'fields'} == set(json.loads((out / 'cameras.json').read_text()))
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
    assert cli.main(['slice-view', str(out), '--camera', 'well', '--size', '640x480']) == 0
    assert os.environ['OPENGLCONTEXT_API'] == 'vulkan' and os.environ['OPENGLCONTEXT_BLOOM'] == '0'
    well = json.loads((out / 'cameras.json').read_text())['well']
    assert ran[0][1] == str(out / 'tileset.json') and ran[0][2] == '--eye=' + ','.join('%.2f' % v for v in well['eye'])
    assert ran[0][-2:] == ['--size', '640x480'], 'what the command does not know goes to the viewer'


def test_the_tavern_on_the_hill_is_open_with_its_rooms_shown_by_zones(textures, tmp_path):
    (tmp_path / 'tiles').mkdir()
    _tavern(tmp_path, textures, 10.0, 7)
    data = (tmp_path / 'tiles' / 'tavern.glb').read_bytes()
    document = json.loads(data[20:20 + int.from_bytes(data[12:16], 'little')])
    nodes = {node.get('name'): node for node in document['nodes']}
    hall = document['nodes'].index(nodes['interior-hall'])
    zones = [node['extensions']['OGLC_zone'] for node in document['nodes'] if 'OGLC_zone' in node.get('extensions', {})]
    shown = [zone['extensions']['KHR_node_visibility']['nodes'] for zone in zones if 'KHR_node_visibility' in zone.get('extensions', {})]
    showing = [named for named in shown if hall in named]
    assert nodes['interior-hall']['children'] and showing, 'the hall and what is in it are shown to a camera in a zone'
    assert not [zone for zone in zones if 'environment' in zone or 'KHR_lights_punctual' in zone.get('extensions', {})], \
        'no zone scopes a light or an environment: the renderer then keeps what stands still'
    assert nodes['door-closed']['extensions']['KHR_node_visibility']['visible'] is False, 'the front door stands open'


def test_no_lamp_on_the_hill_is_bright_enough_to_burn_the_stone_beside_it_white(built):
    out, _costs = built
    for name, most in (('tavern', 16.0), ('watch', 20.0)):
        data = (out / 'tiles' / (name + '.glb')).read_bytes()
        length = struct.unpack('<I', data[12:16])[0]
        lights = json.loads(data[20:20 + length])['extensions']['KHR_lights_punctual']['lights']
        assert lights and max(light['intensity'] for light in lights) <= most, name
