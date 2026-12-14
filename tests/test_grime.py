"""Soot and squalor on what is not a building: the ground, the streets, the cloth of the stalls."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.grime import grime_mesh
from openglcontext_towns.meshbuilder import MeshBuilder


def built(library):
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    for k, name in enumerate(('cobble_warm', 'awning_red', 'plaster_cream', 'lamp')):
        mesh.quad(name, (k * 3, 0, 0), (k * 3 + 2, 0, 0), (k * 3 + 2, 2, 0), (k * 3, 2, 0), cell=4.0)
    return mesh.mesh()


def colours(mesh, name: str) -> np.ndarray:
    return next(p.attributes['COLOR_0'] for p in mesh.primitives if p.extras['material'] == name)[:, :3]


def test_nothing_changes_at_no_squalor_and_no_darkness(library) -> None:
    mesh = built(library)
    assert grime_mesh(mesh, 0.0, 0.0) is mesh


def test_a_dark_town_has_dark_streets_and_dusty_stalls_and_leaves_buildings_and_lamps_to_themselves(library) -> None:
    before = built(library)
    after = grime_mesh(before, 0.0, 1.0)
    assert colours(after, 'cobble_warm').mean() <= 0.4 * colours(before, 'cobble_warm').mean()
    stall = colours(after, 'awning_red')
    assert stall.mean() < colours(before, 'awning_red').mean() and stall[:, 2].mean() < stall[:, 0].mean()      # darker and browner
    assert np.allclose(colours(after, 'plaster_cream'), colours(before, 'plaster_cream'))                           # walls carry their own soot
    assert np.allclose(colours(after, 'lamp'), colours(before, 'lamp'))


def test_squalor_browns_the_ground_with_mud(library) -> None:
    before = built(library)
    after = grime_mesh(before, 1.0, 0.0)
    ground = colours(after, 'cobble_warm')
    assert ground[:, 2].mean() < colours(before, 'cobble_warm')[:, 2].mean() and ground.mean() < colours(before, 'cobble_warm').mean()
