"""The small-vector arithmetic the mesh builder calls tens of thousands of times a building."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.vecmath import cross, norm, unit


@pytest.mark.parametrize('shape_a, shape_b', [((3,), (3,)), ((6, 3), (6, 3)), ((6, 3), (3,)), ((3,), (6, 3)), ((4, 5, 3), (4, 5, 3)), ((4, 5, 3), (3,))])
def test_cross_matches_numpy(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> None:
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=shape_a), rng.normal(size=shape_b)
    assert np.allclose(cross(a, b), np.cross(a, b), atol=1e-12)


def test_cross_takes_sequences() -> None:
    assert np.allclose(cross([1, 0, 0], (0, 1, 0)), [0, 0, 1])


def test_norm_and_unit_match_numpy() -> None:
    rng = np.random.default_rng(6)
    v = rng.normal(size=(7, 3))
    assert np.allclose(norm(v), np.linalg.norm(v, axis=1))
    assert np.isclose(norm(v[0]), np.linalg.norm(v[0]))
    assert np.allclose(unit(v[0]), v[0] / np.linalg.norm(v[0]))
    assert np.allclose(unit(np.zeros(3)), 0.0)                  # a zero vector stays zero


def test_colours_applied_at_the_end_of_a_building_are_the_colours_applied_as_it_went(library) -> None:
    """Under a frame's weathering the colour of every vertex is worked out once for a material, after the building, not once a box."""
    from openglcontext_towns.frame import Frame, Weathering
    from openglcontext_towns.meshbuilder import MeshBuilder
    from openglcontext_towns.rng import Stream

    def build(defer: bool) -> dict[str, np.ndarray]:
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.8)
        weathering = Weathering(Stream(3, 'w'), age=0.7, height=8.0, size=(5, 8))
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, weathering)
        with frame.active():
            mesh.defer_colors = defer
            for k in range(12):
                frame.box('oak_dark' if k % 2 else 'stone_warm', np.array([k * 0.7, 0.0, 0.0]), np.eye(3), (0.5, 2.0 + 0.1 * k, 0.4))
                frame.quad('plaster_cream', (k, 0, 0), (k + 1, 0, 0), (k + 1, 3, 0), (k, 3, 0), cell=2.0)
        return {name: chunk.arrays()['colors'] for name, chunk in mesh.chunks.items()}

    now, later = build(False), build(True)
    assert now.keys() == later.keys()
    for name in now:
        assert np.allclose(now[name], later[name], atol=1e-9), name
