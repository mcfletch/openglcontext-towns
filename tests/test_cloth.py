"""Cloth sheets for the engine's soft bodies: shape, pins and where the town makes them."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.cloth import awning_sheet, hanging_sheet
from openglcontext_towns.frame import Frame
from openglcontext_towns.landmarks import market_stall
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream


def test_an_awning_sags_between_its_front_corners_and_is_pinned_where_tied() -> None:
    sheet = awning_sheet('awning_red', (0, 3, 0), (3, 3, 0), (0, 2.4, 2), (3, 2.4, 2), sag=0.2, ripple=0.0)
    p = sheet.positions
    assert p[:, 0].min() >= -1e-6 and p[:, 0].max() <= 3.0 + 1e-6 and p[:, 2].max() == np.float32(2.0)
    top = [i for i in sheet.pinned if p[i, 2] < 1e-6]
    assert len(top) >= 5 and all(abs(p[i, 1] - 3.0) < 1e-6 for i in top)
    front_pins = [i for i in sheet.pinned if p[i, 2] > 1.9]
    assert len(front_pins) == 2
    free_front = p[(p[:, 2] > 1.99) & ~np.isin(np.arange(len(p)), front_pins)]
    assert free_front[:, 1].min() < 2.4 - 0.15  # the free edge hangs below the line between the corners


def test_normals_are_unit_and_triangles_index_the_grid() -> None:
    sheet = hanging_sheet('curtain', (0, 2, 0), (1.5, 2, 0), 1.0)
    assert np.allclose(np.linalg.norm(sheet.normals, axis=1), 1.0, atol=1e-4)
    assert sheet.indices.max() == len(sheet.positions) - 1
    assert len(sheet.indices) % 3 == 0


def test_a_market_stall_makes_cloth_not_flat_quads(library) -> None:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    market_stall(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0), 0.0, 0.0, 0.0, 0.0, Stream(1, 's'))
    assert len(mesh.cloths) == 2
    assert {c.material.startswith('awning_') for c in mesh.cloths} == {True}


def test_region_hands_back_the_cloth_it_made(library) -> None:
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import Levels, TownGeometry
    from openglcontext_towns.town import Town

    from .test_town import small_plan
    town = Town(small_plan(), RollingTerrain(3, relief=4.0))
    cloths: list = []
    TownGeometry(town, library).region((-30.0, -30.0, 30.0, 30.0), (0.0, 0.0), Levels(60.0, 80.0), ground=False, props=False, cloths=cloths)
    assert len(cloths) > 10


def test_awning_is_cut_longer_than_the_span_between_its_ties() -> None:
    """Slack: the front edge's length along the cloth exceeds the straight line between its two pinned corners."""
    sheet = awning_sheet('awning_red', (0, 3, 0), (3, 3, 0), (0, 2.4, 2), (3, 2.4, 2))
    p = sheet.positions
    columns = len([i for i in sheet.pinned if p[i, 2] < 1e-6]) - 1
    front = p[-(columns + 1):]
    along = float(np.sum(np.linalg.norm(np.diff(front, axis=0), axis=1)))
    assert along > 3.0 * 1.02
    assert sheet.wind != (0.0, 0.0, 0.0)
