"""Painted ground: weights that sum to one, earth worn along a way, and blocks written once."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.groundtex import BLOCK, LAYERS, GroundPainter


def painter(tmp_path: Path) -> GroundPainter:
    ways = np.array([[x, 0.0] for x in np.linspace(-60.0, 60.0, 120)])
    for stem, _ in LAYERS.values():
        Image.new('RGB', (8, 8), (40, 120, 40) if stem.startswith('grass_diff') else (120, 90, 60)).save(tmp_path / (stem + '.jpg'))
    return GroundPainter(tmp_path, 3, ways, lambda x, z: (np.abs(x - 20.0) < 4.0) & (np.abs(z - 15.0) < 4.0), pixels_per_metre=2.0)


def test_weights_are_a_partition_of_one(tmp_path: Path) -> None:
    p = painter(tmp_path)
    gx, gz = np.meshgrid(np.linspace(-40, 40, 17), np.linspace(-40, 40, 17))
    w = p.weights(gx, gz)
    assert set(w) == set(LAYERS)
    assert np.allclose(sum(w.values()), 1.0)
    assert all(float(v.min()) >= 0.0 for v in w.values())


def test_earth_wears_bare_beside_a_way_and_under_a_building(tmp_path: Path) -> None:
    p = painter(tmp_path)
    near = p.weights(np.array([[-10.0]]), np.array([[1.0]]))
    far = p.weights(np.array([[-10.0]]), np.array([[40.0]]))
    on_building = p.weights(np.array([[20.0]]), np.array([[15.0]]))
    assert near['earth'][0, 0] > far['earth'][0, 0] + 0.3
    assert on_building['earth'][0, 0] > far['earth'][0, 0] + 0.3
    assert far['grass'][0, 0] > 0.4


def test_a_block_is_painted_once_and_is_not_one_flat_colour(tmp_path: Path) -> None:
    p = painter(tmp_path)
    name = p.paint(0, 0)
    target = tmp_path / (name + '_diff.jpg')
    assert target.exists()
    first = target.stat().st_mtime_ns
    assert p.paint(0, 0) == name and target.stat().st_mtime_ns == first
    image = np.asarray(Image.open(target), dtype='f4')
    assert image.shape[0] == int(BLOCK * 2.0)
    assert image.std(axis=(0, 1)).max() > 4.0
