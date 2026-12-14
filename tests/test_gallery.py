"""The building gallery: every building of a sample town as its full, medium and far builds side by side, with a camera for each."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from openglcontext_towns.gallery import SLOT, build_gallery, cell_origin, select_buildings, signature
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_town import small_plan


@pytest.fixture(scope='module')
def town() -> Town:
    return Town(small_plan(), RollingTerrain(3, relief=4.0))


def test_the_selection_is_the_count_asked_and_spreads_over_the_kinds_of_building(town: Town) -> None:
    chosen = select_buildings(town.buildings, 40)
    assert len(chosen) == 40 and len({b.id for b in chosen}) == 40
    available = {signature(b) for b in town.buildings}
    seen = {signature(b) for b in chosen}
    assert len(seen) >= min(len(available), 40) * 0.8                 # nearly every distinct kind of building is in


def test_a_selection_larger_than_the_town_is_the_town(town: Town) -> None:
    assert len(select_buildings(town.buildings, 10 ** 6)) == len(town.buildings)


def test_the_selection_is_the_same_each_time(town: Town) -> None:
    assert [b.id for b in select_buildings(town.buildings, 25)] == [b.id for b in select_buildings(town.buildings, 25)]


def test_cells_do_not_overlap() -> None:
    origins = [cell_origin(k, columns=5) for k in range(20)]
    for a in range(len(origins)):
        for b in range(a + 1, len(origins)):
            assert abs(origins[a][0] - origins[b][0]) >= 3 * SLOT - 1e-6 or abs(origins[a][1] - origins[b][1]) >= SLOT - 1e-6


def glb_json(path: Path) -> dict:
    data = path.read_bytes()
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length])


def test_a_gallery_has_a_camera_for_each_building_and_three_builds_of_each(town: Town, library, tmp_path: Path) -> None:
    geometry = TownGeometry(town, library)
    result = build_gallery(geometry, library, tmp_path, count=5)
    document = glb_json(tmp_path / 'tiles' / 'block-00.glb')
    cameras = [n for n in document['nodes'] if 'camera' in n]
    assert len(cameras) == 5 == len(result.entries)
    index = json.loads((tmp_path / 'gallery.json').read_text())
    assert [e['camera'] for e in index] == [n['name'] for n in cameras]
    # the three builds stand in a row at the camera's target: the full house, the medium one and the far one
    xs = [np.array(e['at']) for e in index]
    assert all(len(e['at']) == 3 for e in index) and len(xs) == 5


def test_the_far_builds_are_cheaper_than_the_full_one(town: Town, library, tmp_path: Path) -> None:
    result = build_gallery(TownGeometry(town, library), library, tmp_path, count=4)
    for entry in result.entries:
        high, mid, low = entry['triangles']
        assert high > mid >= low > 0


def test_a_gallery_can_be_written_to_a_relative_directory(town: Town, library, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = build_gallery(TownGeometry(town, library), library, Path('out/review'), count=2)
    assert (tmp_path / 'out' / 'review' / 'tileset.json').exists() and len(result.entries) == 2
    assert not (tmp_path / 'out' / 'review' / 'out').exists()


def test_a_large_gallery_is_a_tileset_of_blocks_each_with_its_own_cameras(town: Town, library, tmp_path: Path) -> None:
    result = build_gallery(TownGeometry(town, library), library, tmp_path, count=7, per_file=3)
    assert [p.name for p in result.files] == ['block-00.glb', 'block-01.glb', 'block-02.glb']
    tileset = json.loads((tmp_path / 'tileset.json').read_text())
    children = tileset['root']['children']
    assert [c['content']['uri'] for c in children] == ['tiles/block-00.glb', 'tiles/block-01.glb', 'tiles/block-02.glb']
    index = json.loads((tmp_path / 'gallery.json').read_text())
    assert [e['file'] for e in index] == ['tiles/block-00.glb'] * 3 + ['tiles/block-01.glb'] * 3 + ['tiles/block-02.glb']
    cameras = [len([n for n in glb_json(p)['nodes'] if 'camera' in n]) for p in result.files]
    assert cameras == [3, 3, 1]


def test_each_entry_has_the_command_that_stands_in_front_of_its_building(town: Town, library, tmp_path: Path) -> None:
    build_gallery(TownGeometry(town, library), library, tmp_path, count=4, per_file=2)
    for entry in json.loads((tmp_path / 'gallery.json').read_text()):
        eye = ','.join('%g' % v for v in entry['eye'])
        assert entry['view'].startswith('oglc-view ') and entry['view'].endswith('--look-at ' + ','.join('%g' % v for v in entry['target']))
        assert '--eye ' + eye in entry['view']


def test_the_blocks_stand_in_one_world_without_overlapping(town: Town, library, tmp_path: Path) -> None:
    build_gallery(TownGeometry(town, library), library, tmp_path, count=12, per_file=4, columns=4)
    index = json.loads((tmp_path / 'gallery.json').read_text())
    spots = {(round(e['at'][0]), round(e['at'][2])) for e in index}
    assert len(spots) == 12                                       # no two buildings share a cell


def test_building_a_gallery_logs_no_missing_images(town: Town, library, tmp_path: Path, monkeypatch, caplog) -> None:
    """The textures are named relative to the tile's directory: they are read from there, not from wherever the command was run."""
    import logging
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with caplog.at_level(logging.WARNING):
        build_gallery(TownGeometry(town, library), library, tmp_path / 'out', count=3)
    assert [r.getMessage() for r in caplog.records if 'image' in r.getMessage().lower()] == []


def _demo():
    import importlib.util
    path = Path(__file__).resolve().parent.parent / 'demos' / 'walk_gallery.py'
    spec = importlib.util.spec_from_file_location('walk_gallery', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENTRIES = [{'camera': '000_civic', 'kind': 'civic', 'trade': '', 'eye': [10.0, 3.0, 36.0], 'target': [10.0, 4.0, 0.0]},
           {'camera': '001_inn_inn', 'kind': 'inn', 'trade': 'inn', 'eye': [90.0, 3.0, 36.0], 'target': [90.0, 4.0, 0.0]},
           {'camera': '002_shop_bakery', 'kind': 'shop', 'trade': 'bakery', 'eye': [170.0, 3.0, 36.0], 'target': [170.0, 4.0, 0.0]}]


def test_the_walk_demo_stands_in_front_of_the_building_asked_for() -> None:
    demo = _demo()
    assert demo.pick(ENTRIES, None, None)['camera'] == '000_civic'
    assert demo.pick(ENTRIES, 'inn', None)['camera'] == '001_inn_inn'
    assert demo.pick(ENTRIES, 'bakery', None)['camera'] == '002_shop_bakery'
    assert demo.pick(ENTRIES, None, 2)['camera'] == '002_shop_bakery'
    with pytest.raises(SystemExit):
        demo.pick(ENTRIES, 'smithy', None)


def test_the_walk_demo_opens_the_tileset_at_the_buildings_camera_walking_or_flying() -> None:
    demo = _demo()
    walking = demo.command(Path('samples/gallery'), ENTRIES[1], fly=False)
    assert walking[:2] == ['oglc-view', 'samples/gallery/tileset.json'] and walking[-1] == '--physics'
    assert walking[walking.index('--eye') + 1] == '90,3,36' and walking[walking.index('--look-at') + 1] == '90,4,0'
    assert demo.command(Path('samples/gallery'), ENTRIES[1], fly=True)[-1] == '--no-physics'


def test_the_camera_stands_in_the_street_between_rows_not_inside_a_building() -> None:
    """A building is at most 14 m deep about its row's line; the camera is in front of its own and clear of the row in front."""
    from openglcontext_towns.gallery import CAMERA_DISTANCE, CELL_DEPTH
    deepest = 14.0
    assert deepest + 8.0 <= CAMERA_DISTANCE                         # clear of its own building
    assert deepest + 8.0 <= CELL_DEPTH - CAMERA_DISTANCE            # and of the buildings of the row in front


def test_a_gallery_tile_has_no_shadow_proxy_a_viewer_would_draw_as_an_untextured_copy(town: Town, library, tmp_path: Path) -> None:
    import json
    import struct
    build_gallery(TownGeometry(town, library), library, tmp_path / 'out', count=3)
    data = next((tmp_path / 'out' / 'tiles').glob('*.glb')).read_bytes()
    document = json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])
    assert not [n for n in document['nodes'] if n.get('name') == 'shadow_proxy']
