"""The town written as a 3D Tiles dataset, the foliage cards and the grass mask."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from opengl_towns.leafcards import CLUMPS, bake_clump_cards

from .test_town import small_plan


def glb_json(path: Path) -> dict:
    data = path.read_bytes()
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length])


def test_each_clump_card_is_a_cut_out_with_leaves_in_it(tmp_path) -> None:
    from PIL import Image
    bake_clump_cards(tmp_path)
    for name in CLUMPS:
        image = np.asarray(Image.open(tmp_path / ('clump_%s_diff.png' % name)))
        alpha = image[..., 3]
        assert set(np.unique(alpha)) <= {0, 255}
        assert 0.2 < float((alpha > 0).mean()) < 0.9
        green = image[alpha > 0][:, 1].mean()
        assert green > image[alpha > 0][:, 2].mean()


def test_a_flowering_card_has_blossoms_of_its_colour(tmp_path) -> None:
    from PIL import Image
    bake_clump_cards(tmp_path)
    red = np.asarray(Image.open(tmp_path / 'clump_flower_red_diff.png'))
    plain = np.asarray(Image.open(tmp_path / 'clump_leaf_diff.png'))
    def reds(image):
        lit = image[..., 3] > 0
        return int(((image[..., 0] > 150) & (image[..., 1] < 80) & lit).sum())
    assert reds(red) > 40 and reds(plain) == 0


def test_the_grass_mask_is_bare_on_a_road_and_a_building_and_green_on_open_ground(library) -> None:
    from opengl_towns.cover import GrassMask
    from opengl_towns.terrain import RollingTerrain
    from opengl_towns.tiles import TownGeometry
    from opengl_towns.town import Town
    geometry = TownGeometry(Town(small_plan(), RollingTerrain(3, relief=4.0)), library)
    mask = GrassMask(geometry)
    profile = geometry.grading.profiles[0]
    on_road = mask(profile.centre[:5, 0], profile.centre[:5, 1])
    assert float(on_road.max()) < 0.02
    from opengl_towns.biography import footprints
    middle = footprints(geometry.town.buildings[0])[0].mean(axis=0)
    assert float(mask(np.array(middle[0]), np.array(middle[1]))) < 0.02
    xs, zs = np.meshgrid(np.linspace(-120, 120, 40), np.linspace(-120, 120, 40))
    assert float(mask(xs, zs).max()) > 0.5


@pytest.fixture(scope='module')
def baked(library, tmp_path_factory):
    from opengl_towns.bake import bake_town
    from opengl_towns.streaming import TownTiles
    from opengl_towns.terrain import RollingTerrain
    from opengl_towns.tiles import TownGeometry
    from opengl_towns.town import Town
    geometry = TownGeometry(Town(small_plan(), RollingTerrain(3, relief=4.0)), library)
    tiles = TownTiles(geometry, library, cell=48.0)
    out = tmp_path_factory.mktemp('baked')
    return out, bake_town(tiles, library, out, extent=40.0)


def test_a_baked_town_is_a_tileset_of_small_tiles_over_shared_pictures(baked) -> None:
    out, result = baked
    document = json.loads(result.tileset.read_text())
    assert document['asset']['version'] == '1.1'
    uris = []

    def walk(tile: dict, parent_error: float) -> None:
        assert tile['geometricError'] <= parent_error + 1e-9
        if 'content' in tile:
            uris.append(tile['content']['uri'])
        for child in tile.get('children', []):
            walk(child, tile['geometricError'])
    walk(document['root'], document['geometricError'])
    assert len(uris) == result.tiles and all((out / u).is_file() for u in uris)
    assert 'tiles/apron.glb' in uris
    assert any(u.endswith('_full.glb') for u in uris) and any(u.endswith('_distant.glb') for u in uris)


def test_each_tile_names_its_pictures_by_path_instead_of_carrying_them(baked) -> None:
    out, _ = baked
    tile = next(out.glob('tiles/*_full.glb'))
    document = glb_json(tile)
    images = document['images']
    assert images and all('uri' in image and 'bufferView' not in image for image in images)
    assert all((tile.parent / image['uri']).resolve().is_file() for image in images)
    assert tile.stat().st_size < 60e6


def test_a_cell_is_drawn_from_distant_to_full_as_the_camera_nears(baked) -> None:
    out, result = baked
    root = json.loads(result.tileset.read_text())['root']

    def chains(tile: dict):
        if 'content' in tile and tile['content']['uri'].endswith('_distant.glb'):
            yield tile
        for child in tile.get('children', []):
            yield from chains(child)
    found = list(chains(root))
    assert found
    chain = found[0]
    errors = [chain['geometricError']]
    while chain.get('children'):
        chain = chain['children'][0]
        errors.append(chain['geometricError'])
    assert errors == sorted(errors, reverse=True) and errors[-1] == 0.0 and len(errors) == 3


def test_a_baked_tileset_says_its_units_are_metres(baked) -> None:
    _, result = baked
    assert json.loads(result.tileset.read_text())['asset']['extras'] == {'unit': 'metre'}


def test_the_walk_demo_script_describes_itself() -> None:
    import subprocess
    import sys
    script = Path(__file__).resolve().parent.parent / 'demos' / 'walk_town.py'
    done = subprocess.run([sys.executable, str(script), '--help'], capture_output=True, text=True, check=True)  # noqa: S603 the project's own script
    assert '--style' in done.stdout and '--fly' in done.stdout


def test_the_engine_loads_a_tile_and_finds_every_picture(baked, caplog) -> None:
    from OpenGLContext.viewer.source import load_gltf_source
    out, _ = baked
    tile = next(out.glob('tiles/*_full.glb'))
    with caplog.at_level('WARNING'):
        scene = load_gltf_source(str(tile))
    assert scene.group is not None
    assert 'failed to decode' not in caplog.text and 'leads out' not in caplog.text
