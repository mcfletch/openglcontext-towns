"""The town written as a 3D Tiles dataset, the foliage cards and the grass mask."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from openglcontext_towns.leafcards import CLUMPS, bake_clump_cards

from .test_town import small_plan


def glb_json(path: Path) -> dict:
    data = path.read_bytes()
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length])


def card_image(directory: Path, name: str) -> np.ndarray:
    """One card's pixels, cut out of the atlas by its texture coordinates."""
    from PIL import Image

    from openglcontext_towns.leafcards import ATLAS, card_uv
    atlas = np.asarray(Image.open(directory / (ATLAS + '_diff.png')))
    (u0, v1), (u1, _), _, (_, v0) = card_uv(name)
    h, w = atlas.shape[:2]
    return atlas[int(round(v0 * h)):int(round(v1 * h)), int(round(u0 * w)):int(round(u1 * w))]


def test_each_clump_card_is_a_cut_out_with_leaves_in_it(tmp_path) -> None:
    bake_clump_cards(tmp_path)
    for name in CLUMPS:
        image = card_image(tmp_path, name)
        alpha = image[..., 3]
        assert set(np.unique(alpha)) <= {0, 255}
        assert 0.2 < float((alpha > 0).mean()) < 0.9
        green = image[alpha > 0][:, 1].mean()
        assert green > image[alpha > 0][:, 2].mean()


def test_the_cards_share_one_texture_so_a_tile_draws_them_as_one(library) -> None:
    textures = {library['clump_' + name].texture for name in CLUMPS}
    assert len(textures) == 1


def test_a_flowering_card_has_blossoms_of_its_colour(tmp_path) -> None:
    bake_clump_cards(tmp_path)
    red = card_image(tmp_path, 'flower_red')
    plain = card_image(tmp_path, 'leaf')

    def reds(image):
        lit = image[..., 3] > 0
        return int(((image[..., 0] > 150) & (image[..., 1] < 80) & lit).sum())
    assert reds(red) > 40 and reds(plain) == 0


def test_the_grass_mask_is_bare_on_a_road_and_a_building_and_green_on_open_ground(library) -> None:
    from openglcontext_towns.cover import GrassMask
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town
    geometry = TownGeometry(Town(small_plan(), RollingTerrain(3, relief=4.0)), library)
    mask = GrassMask(geometry)
    profile = geometry.grading.profiles[0]
    on_road = mask(profile.centre[:5, 0], profile.centre[:5, 1])
    assert float(on_road.max()) < 0.02
    from openglcontext_towns.biography import footprints
    middle = footprints(geometry.town.buildings[0])[0].mean(axis=0)
    assert float(mask(np.array(middle[0]), np.array(middle[1]))) < 0.02
    xs, zs = np.meshgrid(np.linspace(-120, 120, 40), np.linspace(-120, 120, 40))
    assert float(mask(xs, zs).max()) > 0.5


@pytest.fixture(scope='module')
def baked(library, tmp_path_factory):
    from openglcontext_towns.bake import bake_town
    from openglcontext_towns.streaming import TownTiles
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town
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
    assert any(u.endswith('_full.glb') for u in uris) and any(u.startswith('tiles/g1_') for u in uris)


def test_each_tile_names_its_pictures_by_path_instead_of_carrying_them(baked) -> None:
    out, _ = baked
    tile = next(out.glob('tiles/*_full.glb'))
    document = glb_json(tile)
    images = document['images']
    assert images and all('uri' in image and 'bufferView' not in image for image in images)
    assert all((tile.parent / image['uri']).resolve().is_file() for image in images)
    assert tile.stat().st_size < 60e6


def test_a_walking_tile_wears_the_pictures_of_its_walls(baked) -> None:
    out, _ = baked
    pictured = [image['uri'] for tile in out.glob('tiles/g1_*.glb') for image in glb_json(tile).get('images', [])
                if image['uri'].rpartition('/')[2].startswith(('atlas_', 'front_'))]
    assert pictured


def test_a_cell_is_drawn_from_distant_to_walking_to_full_as_the_camera_nears(baked) -> None:
    out, result = baked
    root = json.loads(result.tileset.read_text())['root']
    seen: dict[str, list[float]] = {'g2': [], 'g1': [], 'full': []}

    def walk(tile: dict, ancestors: list[float]) -> None:
        uri = tile.get('content', {}).get('uri', '')
        for kind in seen:
            if ('/' + kind) in uri or uri.startswith('tiles/' + kind) or (kind == 'full' and uri.endswith('_full.glb')):
                seen[kind].append(tile['geometricError'])
                assert all(tile['geometricError'] <= a + 1e-9 for a in ancestors)
        for child in tile.get('children', []):
            walk(child, [*ancestors, tile['geometricError']])
    walk(root, [])
    assert seen['full'] and all(e == 0.0 for e in seen['full'])
    assert seen['g1'] and all(e > 0.0 for e in seen['g1'])


def test_a_baked_tileset_says_its_units_are_metres(baked) -> None:
    _, result = baked
    assert json.loads(result.tileset.read_text())['asset']['extras']['unit'] == 'metre'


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


def test_the_bands_are_replaced_at_the_distances_asked_for() -> None:
    from openglcontext_towns.bake import SSE, VIEW_SCALE, band_errors
    full, walking, distant = band_errors(40.0, 100.0)
    assert full == 0.0
    assert abs(walking * VIEW_SCALE / SSE - 40.0) < 1e-6 and abs(distant * VIEW_SCALE / SSE - 100.0) < 1e-6
    assert 0.0 < walking < distant < 3.0


def test_a_baked_tileset_carries_the_camera_it_opens_at(library, tmp_path) -> None:
    from openglcontext_towns.bake import bake_town
    from openglcontext_towns.streaming import TownTiles
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town
    geometry = TownGeometry(Town(small_plan(), RollingTerrain(3, relief=4.0)), library)
    tiles = TownTiles(geometry, library, cell=48.0)
    result = bake_town(tiles, library, tmp_path, extent=40.0, camera=((1.0, 2.5, 30.0), (1.0, 2.5, 10.0)))
    extras = json.loads(result.tileset.read_text())['asset']['extras']
    assert extras['unit'] == 'metre' and extras['camera'] == {'eye': [1.0, 2.5, 30.0], 'target': [1.0, 2.5, 10.0]}


def test_a_baked_town_has_a_root_document_for_each_hour(baked) -> None:
    out, result = baked
    day = json.loads(result.tileset.read_text())
    for hour in ('day', 'dusk', 'night'):
        document = json.loads((out / ('tileset-%s.json' % hour)).read_text())
        environment = document['asset']['extras']['environment']
        assert set(environment) >= {'sky', 'ground', 'light'}
        assert document['root'] == day['root']                       # the same tiles
    dusk, night = (json.loads((out / ('tileset-%s.json' % h)).read_text())['asset']['extras']['environment'] for h in ('dusk', 'night'))
    assert dusk != night and 'fog' in night and 'fog' not in json.loads((out / 'tileset-day.json').read_text())['asset']['extras']['environment']
    assert day['asset']['extras']['environment'] == json.loads((out / 'tileset-day.json').read_text())['asset']['extras']['environment']


def test_a_baked_tileset_asks_for_the_memory_its_tiles_need(baked) -> None:
    from openglcontext_towns.bake import RESIDENT_MEGABYTES
    _, result = baked
    assert json.loads(result.tileset.read_text())['asset']['extras']['memory'] == RESIDENT_MEGABYTES >= 1024
