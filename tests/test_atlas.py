"""The wall pictures of a tile packed into one atlas, so they cost one draw."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from opengl_extrusions import Mesh, Primitive
from PIL import Image

from openglcontext_towns.atlas import GUTTER, SIDES, atlas_pictures
from openglcontext_towns.elevation import emissive_path
from openglcontext_towns.materials import Material, MaterialLibrary


def _quad(name: str, x: float) -> Primitive:
    positions = np.array([[x, 0, 0], [x + 1, 0, 0], [x + 1, 1, 0], [x, 1, 0]], dtype='f4')
    return Primitive({'POSITION': positions, 'NORMAL': np.tile([0, 0, 1], (4, 1)).astype('f4'),
                      'TEXCOORD_0': np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype='f4'), 'TANGENT': np.tile([1, 0, 0, 1], (4, 1)).astype('f4'),
                      'COLOR_0': np.ones((4, 4), dtype='f4')}, np.array([0, 1, 2, 0, 2, 3], dtype='u4'), material=0, extras={'material': name})


def _library(tmp_path: Path, pictures: dict[str, tuple[tuple[int, int], tuple[int, int, int]]]) -> MaterialLibrary:
    library = MaterialLibrary(tmp_path)
    library.add(Material('stone'))
    for name, (size, colour) in pictures.items():
        Image.new('RGB', size, colour).save(tmp_path / ('%s_diff.png' % name))
        library.add(Material(name, texture=name, scale=1.0))
    return library


def _mesh(names: list[str]) -> Mesh:
    primitives = [_quad(name, float(k)) for k, name in enumerate(names)]
    primitives.append(_quad('stone', 99.0))
    return Mesh(primitives, 'tile', [{'name': p.extras['material']} for p in primitives])


def _atlas_of(library: MaterialLibrary, mesh: Mesh) -> tuple[Primitive, np.ndarray]:
    primitive = next(p for p in mesh.primitives if p.extras['material'].startswith('atlas_'))
    material = library[primitive.extras['material']]
    with Image.open(library.colour_path(material)) as image:
        return primitive, np.asarray(image.convert('RGBA'))


def test_the_pictures_of_a_tile_are_one_primitive_and_the_rest_are_left(tmp_path: Path) -> None:
    library = _library(tmp_path, {'front_a': ((40, 60), (200, 0, 0)), 'back_b': ((50, 30), (0, 200, 0)), 'left_c': ((30, 30), (0, 0, 200))})
    result = atlas_pictures(_mesh(['front_a', 'back_b', 'left_c']), library)
    assert sorted(p.extras['material'][:6] for p in result.primitives) == ['atlas_', 'stone']
    primitive, _ = _atlas_of(library, result)
    assert len(primitive.positions) == 12 and len(primitive.indices) == 18
    assert [m['name'] for m in result.materials] == [p.extras['material'] for p in result.primitives]


def test_each_wall_samples_its_own_picture_from_the_atlas(tmp_path: Path) -> None:
    colours = {'front_a': (200, 0, 0), 'back_b': (0, 200, 0), 'left_c': (0, 0, 200)}
    library = _library(tmp_path, {'front_a': ((40, 60), colours['front_a']), 'back_b': ((50, 30), colours['back_b']), 'left_c': ((30, 30), colours['left_c'])})
    result = atlas_pictures(_mesh(list(colours)), library)
    primitive, image = _atlas_of(library, result)
    uv = primitive.attributes['TEXCOORD_0']
    assert uv.min() >= 0.0 and uv.max() <= 1.0
    for k, name in enumerate(colours):
        corner = uv[4 * k:4 * k + 4]
        middle = corner.mean(axis=0)
        pixel = image[int(middle[1] * image.shape[0]), int(middle[0] * image.shape[1])]
        assert tuple(pixel[:3]) == colours[name]


def test_a_picture_has_its_own_edge_round_it_so_filtering_finds_no_neighbour(tmp_path: Path) -> None:
    library = _library(tmp_path, {'front_a': ((40, 60), (200, 0, 0)), 'back_b': ((50, 30), (0, 200, 0))})
    primitive, image = _atlas_of(library, atlas_pictures(_mesh(['front_a', 'back_b']), library))
    uv = primitive.attributes['TEXCOORD_0'][:4]
    left, top = uv[:, 0].min() * image.shape[1], uv[:, 1].min() * image.shape[0]
    for dx, dy in ((-GUTTER, 0), (0, -GUTTER), (-1, -1)):
        assert tuple(image[int(round(top)) + dy, int(round(left)) + dx][:3]) == (200, 0, 0)


def test_pictures_too_big_for_one_atlas_are_reduced_to_fit_it(tmp_path: Path) -> None:
    names = ['front_%02d' % k for k in range(60)]
    library = _library(tmp_path, {name: ((700, 700), (k * 4, 255 - k * 4, 90)) for k, name in enumerate(names)})
    primitive, image = _atlas_of(library, atlas_pictures(_mesh(names), library))
    assert image.shape[1] <= max(SIDES) and image.shape[0] <= max(SIDES)
    uv = primitive.attributes['TEXCOORD_0']
    for k in (0, 31, 59):
        middle = uv[4 * k:4 * k + 4].mean(axis=0)
        assert tuple(image[int(middle[1] * image.shape[0]), int(middle[0] * image.shape[1])][:3]) == (k * 4, 255 - k * 4, 90)


def test_a_tile_with_one_picture_is_left_as_it_is(tmp_path: Path) -> None:
    library = _library(tmp_path, {'front_a': ((40, 60), (200, 0, 0))})
    mesh = _mesh(['front_a'])
    assert atlas_pictures(mesh, library) is mesh


def test_the_same_pictures_make_the_same_atlas(tmp_path: Path) -> None:
    library = _library(tmp_path, {'front_a': ((40, 60), (200, 0, 0)), 'back_b': ((50, 30), (0, 200, 0))})
    first = atlas_pictures(_mesh(['front_a', 'back_b']), library)
    second = atlas_pictures(_mesh(['front_a', 'back_b']), library)
    assert [p.extras['material'] for p in first.primitives] == [p.extras['material'] for p in second.primitives]


def test_the_light_of_a_picture_is_packed_where_the_picture_is(tmp_path: Path) -> None:
    library = _library(tmp_path, {'front_a': ((40, 60), (200, 0, 0)), 'back_b': ((50, 30), (0, 200, 0))})
    Image.new('RGB', (40, 60), (255, 150, 50)).save(tmp_path / 'front_a_emi.png')
    result = atlas_pictures(_mesh(['front_a', 'back_b']), library)
    primitive, image = _atlas_of(library, result)
    with Image.open(emissive_path(library.colour_path(library[primitive.extras['material']]))) as lit:
        glow = np.asarray(lit.convert('RGBA'))
    assert glow.shape == image.shape
    uv = primitive.attributes['TEXCOORD_0']
    for k, expected in ((0, (255, 150, 50)), (1, (0, 0, 0))):
        middle = uv[4 * k:4 * k + 4].mean(axis=0)
        assert tuple(glow[int(middle[1] * glow.shape[0]), int(middle[0] * glow.shape[1])][:3]) == expected


def test_pictures_with_no_light_make_an_atlas_with_none(tmp_path: Path) -> None:
    library = _library(tmp_path, {'front_a': ((40, 60), (200, 0, 0)), 'back_b': ((50, 30), (0, 200, 0))})
    primitive, _ = _atlas_of(library, atlas_pictures(_mesh(['front_a', 'back_b']), library))
    assert not emissive_path(library.colour_path(library[primitive.extras['material']])).exists()
