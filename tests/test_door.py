"""The hood over a door: a pent roof of some thickness on supports that stay under it."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.parts import Opening, WallFrame, door

HEIGHT = 2.1


def hooded_door(library) -> MeshBuilder:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    door(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None), WallFrame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), Opening(1.0, 0.0, 2.0, HEIGHT, 'door'),
         door_mat='door_oak', iron='iron', frame_mat='oak_dark', stone='stone_step', canopy=('roof_tile_red', 'roof_edge'))
    return mesh


def triangles(mesh: MeshBuilder, material: str) -> np.ndarray:
    arrays = mesh.chunks[material].arrays()
    return arrays['positions'][arrays['indices'].reshape(-1, 3)].astype('f8')


def hood(mesh: MeshBuilder) -> np.ndarray:
    """The triangles of the hood: its tiles and the boards and edges under and round them."""
    return np.concatenate([triangles(mesh, 'roof_tile_red'), triangles(mesh, 'roof_edge')])


def test_the_hood_has_an_underside_as_well_as_a_top(library) -> None:
    pieces = hood(hooded_door(library))
    normals = np.cross(pieces[:, 1] - pieces[:, 0], pieces[:, 2] - pieces[:, 0])
    assert (normals[:, 1] > 0).sum() >= 2 and (normals[:, 1] < 0).sum() >= 2           # a sheet seen from above and another from below


def test_the_hood_has_thickness_at_its_edge(library) -> None:
    points = hood(hooded_door(library)).reshape(-1, 3)
    front = points[np.isclose(points[:, 2], points[:, 2].max())]
    assert float(np.ptp(front[:, 1])) >= 0.06                                           # the top and the underside are apart at the front


def test_the_supports_stay_under_the_hood(library) -> None:
    mesh = hooded_door(library)
    tiles = triangles(mesh, 'roof_tile_red').reshape(-1, 3)
    reach = float(tiles[:, 2].max())
    back, front = tiles[tiles[:, 2] < 0.02][:, 1].max(), tiles[np.isclose(tiles[:, 2], reach)][:, 1].max()
    top = lambda z: back + (front - back) * z / reach  # noqa: E731 - the slope of the top surface
    beams = triangles(mesh, 'oak_dark').reshape(-1, 3)
    support = beams[(beams[:, 0] > 0.65) & (beams[:, 0] < 2.35) & (beams[:, 2] > 0.05) & (beams[:, 2] < reach - 0.05) & (beams[:, 1] > HEIGHT + 0.2)]
    assert len(support)
    assert all(float(y) <= top(float(z)) - 0.05 for y, z in zip(support[:, 1], support[:, 2]))
