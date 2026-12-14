"""Distant levels draw most of what they carry as vertex colours on one primitive."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.flatten import FLAT, flatten_far
from openglcontext_towns.frame import Frame
from openglcontext_towns.materials import Material
from openglcontext_towns.meshbuilder import MeshBuilder

KEEP = ('facade_', 'roof_')


def build(library, names) -> MeshBuilder:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    for k, name in enumerate(names):
        frame.box(name, np.array([3.0 * k, 0.0, 0.0]), np.eye(3), (2.0, 2.0, 2.0))
    return mesh


def test_what_is_not_kept_becomes_one_primitive_and_the_triangles_are_all_there(library) -> None:
    mesh = build(library, ['oak_dark', 'iron', 'stone_dark', 'cobble_warm', 'roof_tile_red']).mesh()
    flat = flatten_far(mesh, library, KEEP)
    names = [p.extras['material'] for p in flat.primitives]
    assert sorted(names) == sorted([FLAT, 'roof_tile_red'])
    before = sum(len(p.indices) for p in mesh.primitives)
    assert sum(len(p.indices) for p in flat.primitives) == before
    for p in flat.primitives:
        assert int(p.indices.max()) < len(p.positions)


def srgb_to_linear(value: np.ndarray) -> np.ndarray:
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def linear_mean(path: Path) -> np.ndarray:
    """The mean of a picture's colours in linear light, the colour a surface wearing it reflects on average."""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert('RGB'), dtype='f8') / 255.0
    return srgb_to_linear(pixels).reshape(-1, 3).mean(axis=0)


def test_a_flat_surface_has_the_linear_colour_of_its_picture(library, tmp_path: Path) -> None:
    """A mid grey picture is 0.5 as stored and 0.214 in light: vertex colours are linear, so the far surface must be 0.214 to match it."""
    Image.fromarray(np.full((16, 16, 3), 128, dtype='u1')).save(tmp_path / 'grey_diff.png')
    library.textures, saved = tmp_path, library.textures
    try:
        library.add(Material('plain_grey', texture='grey', scale=1.0, plain_roughness=1.0))
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
        mesh.box('plain_grey', np.array([0.0, 0.0, 0.0]), np.eye(3), (2.0, 2.0, 2.0))
        flat = next(p for p in flatten_far(mesh.mesh(), library, KEEP).primitives if p.extras['material'] == FLAT)
        assert np.allclose(flat.attributes['COLOR_0'][:, :3], 0.2158, atol=0.01)
    finally:
        library.textures = saved
        library._materials.pop('plain_grey', None)
        library._materials.pop(FLAT, None)


def test_each_material_keeps_its_own_colour_in_the_vertices(library) -> None:
    from openglcontext_towns.consolidate import effective_tint
    names = ['oak_dark', 'plaster_white', 'plaster_ochre']
    flat = next(p for p in flatten_far(build(library, names).mesh(), library, KEEP).primitives if p.extras['material'] == FLAT)
    for k, name in enumerate(names):
        material = library[name]
        expected = linear_mean(library.colour_path(material)) * np.asarray(effective_tint(material, library))
        box = flat.attributes['COLOR_0'][(flat.positions[:, 0] >= 3.0 * k - 1e-6) & (flat.positions[:, 0] <= 3.0 * k + 2.0 + 1e-6)]
        assert np.allclose(box[:, :3], expected, atol=0.02), name


def test_a_painted_ground_block_keeps_its_patchwork_per_vertex(library, tmp_path: Path) -> None:
    picture = np.zeros((16, 16, 3), dtype='u1')
    picture[:, :8] = (200, 40, 40)
    picture[:, 8:] = (40, 40, 200)
    Image.fromarray(picture).save(tmp_path / 'patch_diff.png')
    library.textures, saved = tmp_path, library.textures
    try:
        library.add(Material('ground_9_0_0', texture='patch', scale=10.0, plain_roughness=1.0))
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
        mesh.quad('ground_9_0_0', (0, 0, 10), (10, 0, 10), (10, 0, 0), (0, 0, 0), cell=2.0, u_axis=np.array([1.0, 0, 0]), v_up=np.array([0, 0, -1.0]))
        del frame
        flat = next(p for p in flatten_far(mesh.mesh(), library, KEEP).primitives if p.extras['material'] == FLAT)
        colours = flat.attributes['COLOR_0']
        left, right = colours[flat.positions[:, 0] < 3.0][:, :3].mean(axis=0), colours[flat.positions[:, 0] > 7.0][:, :3].mean(axis=0)
        assert left[0] > left[2] and right[2] > right[0]                    # red on one side of the block, blue on the other
    finally:
        library.textures = saved
        library._materials.pop('ground_9_0_0', None)
        library._materials.pop(FLAT, None)
