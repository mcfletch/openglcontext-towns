"""A road steeper than a walker can climb becomes a flight of steps."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.roadmesh import RISE, STEP_GRADE, mesh_roads
from openglcontext_towns.roadnet import build_surface

MATERIALS = {'main': 'cobble_warm', 'street': 'cobble_warm', 'lane': 'dirt_dark'}


def laid(library, grade: float, length: float = 20.0) -> MeshBuilder:
    surface = build_surface([(0.0, 0.0), (length, 0.0)], {(0, 1): 'street'}, {'street': 2.5})
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=40.0)
    mesh_roads(mesh, surface, height=lambda x, z: grade * np.asarray(x, dtype='f8'), wet=lambda x, z: np.zeros(np.shape(x), dtype=bool),
               bounds=(-60.0, -60.0, 60.0, 60.0), materials=MATERIALS)
    return mesh


def steps(mesh: MeshBuilder) -> np.ndarray:
    """Each triangle of the step stone as three corners."""
    chunk = mesh.chunks.get('stone_step')
    if chunk is None:
        return np.zeros((0, 3, 3))
    arrays = chunk.arrays()
    return arrays['positions'][arrays['indices'].reshape(-1, 3)]


def test_a_gentle_road_has_no_steps_and_a_steep_one_has_them(library) -> None:
    assert len(steps(laid(library, STEP_GRADE * 0.8))) == 0
    assert len(steps(laid(library, STEP_GRADE * 3.0))) > 0


def test_every_riser_of_a_flight_is_a_comfortable_height_and_the_treads_are_flat(library) -> None:
    triangles = steps(laid(library, 0.6))
    flat = triangles[np.ptp(triangles[:, :, 1], axis=1) < 1e-6]
    heights = np.unique(np.round(flat[:, :, 1].mean(axis=1), 4))
    assert len(heights) >= 40                                    # about 12 m of climb in steps of at most RISE
    assert float(np.diff(heights).max()) <= RISE + 1e-3


def test_the_flight_climbs_the_height_the_ground_does(library) -> None:
    triangles = steps(laid(library, 0.6))
    top, bottom = float(triangles[:, :, 1].max()), float(triangles[:, :, 1].min())
    assert 11.0 < top - bottom < 13.0


def rails(mesh: MeshBuilder) -> np.ndarray:
    chunk = mesh.chunks.get('oak_dark')
    if chunk is None:
        return np.zeros((0, 3))
    return chunk.arrays()['positions']


def test_a_flight_has_a_handrail_along_each_side_at_a_hand_height_and_a_gentle_road_has_none(library) -> None:
    assert len(rails(laid(library, STEP_GRADE * 0.8))) == 0
    points = rails(laid(library, 0.6))
    assert len(points) > 0
    # the two sides of a way 5 m wide: rails stand at both edges, within 0.5 m of them
    assert {round(float(z) / 2.5) for z in points[:, 2]} >= {-1, 1}
    ground = 0.6 * points[:, 0]
    above = points[:, 1] - ground
    assert 0.8 <= float(above.max()) <= 1.4 and float(above.min()) > -0.4
