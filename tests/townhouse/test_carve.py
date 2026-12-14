"""The inside of a house cut out of its exterior."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.townhouse.assemble import build_townhouse
from openglcontext_towns.townhouse.carve import carve, interior_boxes
from openglcontext_towns.townhouse.shell import interior_house, shell_of

QUAD = np.array([(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)], dtype='f4')
INDICES = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
HOLE = ((1.0, 1.0, -1.0), (3.0, 2.0, 1.0))


def area(positions: np.ndarray, indices: np.ndarray) -> float:
    t = positions[indices.reshape(-1, 3)].astype('f8')
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)


def centroids(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return positions[indices.reshape(-1, 3)].mean(axis=1)


def within(points: np.ndarray, box: tuple) -> np.ndarray:
    return np.all((points > np.array(box[0]) + 1e-4) & (points < np.array(box[1]) - 1e-4), axis=1)


def test_what_is_inside_the_box_goes_and_the_rest_stays() -> None:
    made, indices = carve({'POSITION': QUAD}, INDICES, [HOLE])
    assert area(made['POSITION'], indices) == np.float64(16.0 - 2.0)
    assert not within(centroids(made['POSITION'], indices), HOLE).any()


def test_every_attribute_is_interpolated_along_the_cut() -> None:
    uvs = QUAD[:, :2] / 4.0
    made, _ = carve({'POSITION': QUAD, 'TEXCOORD_0': uvs}, INDICES, [HOLE])
    assert np.allclose(made['TEXCOORD_0'], made['POSITION'][:, :2] / 4.0)
    assert made['TEXCOORD_0'].dtype == uvs.dtype


def test_a_mesh_clear_of_the_boxes_is_untouched() -> None:
    made, indices = carve({'POSITION': QUAD}, INDICES, [((9.0, 9.0, 9.0), (10.0, 10.0, 10.0))])
    assert np.array_equal(made['POSITION'], QUAD)
    assert np.array_equal(indices, INDICES)


def test_a_face_lying_on_a_side_of_a_box_is_kept() -> None:
    made, indices = carve({'POSITION': QUAD}, INDICES, [((-1.0, -1.0, 0.0), (5.0, 5.0, 1.0))])
    assert area(made['POSITION'], indices) == 16.0


def test_two_boxes_take_both_their_parts() -> None:
    other = ((1.0, 3.0, -1.0), (3.0, 4.0, 1.0))
    made, indices = carve({'POSITION': QUAD}, INDICES, [HOLE, other])
    assert abs(area(made['POSITION'], indices) - 12.0) < 1e-5


def test_a_front_gable_and_a_turret_stay_outside_the_rooms(town, hero_lib) -> None:
    """A front gable is a small house of its own reaching back through the front wall, and a turret is a solid on a corner."""
    spec = town.building('p37cc38bc1497')
    assert spec.house.front_gable > 0 and spec.house.turret
    house = build_townhouse(spec, hero_lib, town.seed)
    exterior = next(n for n in house.nodes if n.name == 'exterior')
    boxes = interior_boxes(house.plan.shell)
    for primitive in exterior.mesh:
        inside = np.zeros(len(primitive.indices) // 3, dtype=bool)
        points = centroids(np.asarray(primitive.positions), np.asarray(primitive.indices))
        for box in boxes:
            inside |= within(points, box)
        assert not inside.any()


def test_the_open_front_door_is_not_cut_away(town, spec, hero_lib) -> None:
    shell = shell_of(spec, town.seed, hero_lib)
    door = shell.front_door
    assert door is not None
    where = np.array([[door.lo - 0.1, 1.0, -0.6]])
    assert not any(within(where, box).any() for box in interior_boxes(shell))


def test_a_house_with_an_interior_has_its_door_in_the_wall(town) -> None:
    spec = town.building('p37cc38bc1497')
    assert spec.house.recess > 0
    assert interior_house(spec.house).recess == 0.0


def test_a_material_wholly_inside_leaves_no_empty_part(town, hero_lib, tmp_path) -> None:
    house = build_townhouse(town.building('p9ba3dc2fbfaf'), hero_lib, town.seed)
    exterior = next(n for n in house.nodes if n.name == 'exterior')
    assert all(len(p.indices) for p in exterior.mesh)
    house.write(tmp_path / 'house.glb')


def test_a_surface_level_with_an_upper_floor_is_cut_too(town, spec, hero_lib) -> None:
    """A front gable's own floor lies exactly where two storeys meet, so a box of one storey alone leaves it."""
    shell = shell_of(spec, town.seed, hero_lib)
    boxes = interior_boxes(shell)
    for storey in shell.storeys[1:]:
        x, z = storey.inner.centre
        assert any(within(np.array([[x, storey.base, z]]), box).any() for box in boxes), storey.index
