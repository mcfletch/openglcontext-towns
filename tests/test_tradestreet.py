"""A street lined with one of each trade and special building, to walk along."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town
from openglcontext_towns.tradestreet import FRONTS, build_trade_street, pick_fronts

from .test_town import small_plan


@pytest.fixture(scope='module')
def town() -> Town:
    return Town(small_plan(), RollingTerrain(3, relief=4.0))


def test_one_building_is_picked_for_each_front_the_town_has(town: Town) -> None:
    picked = pick_fronts(town.buildings)
    labels = [label for label, _spec in picked]
    assert len(labels) == len(set(labels)) and set(labels) <= set(FRONTS)
    assert {'bakery', 'tavern'} <= set(labels)
    for label, spec in picked:
        h = spec.house
        assert label in (spec.kind, h.trade) or (label == 'arcade' and h.arcade) or (label == 'civic' and h.civic)


def test_the_street_is_a_glb_with_a_camera_at_each_end_and_in_front_of_each_building_and_the_buildings_in_a_row(town: Town, library, tmp_path: Path) -> None:
    result = build_trade_street(TownGeometry(town, library), library, tmp_path)
    data = result.path.read_bytes()
    document = json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])
    names = [n['name'] for n in document['nodes'] if 'camera' in n]
    assert names[:2] == ['start', 'end']
    assert names[2:] == [e['label'] for e in result.fronts]                          # a camera in front of each building, by its label
    assert result.length > 20.0 and len(result.fronts) >= 3
    spans = [(e['x0'], e['x1']) for e in result.fronts]
    assert all(a[1] <= b[0] + 1e-6 for a, b in zip(spans, spans[1:]))              # no two overlap
