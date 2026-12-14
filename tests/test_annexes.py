"""Volumes that stand out of a house's plain box: a lean-to annex at the back, a bay window and a recessed doorway."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from openglcontext_towns.biography import BuildingSpec, _smaller, footprints
from openglcontext_towns.compose import build_building, cross_wing_spec
from openglcontext_towns.frame import Frame
from openglcontext_towns.house import HouseSpec, _wing_spec
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

DEPTH = 7.0


def plain(**changes) -> HouseSpec:
    base = HouseSpec(width=7.0, depth=DEPTH, storeys=(2.8, 2.5), jetty=(0.0, 0.0), chimney='none', door_x=0.7, ext_stair=False,
                     wing=0.0, shop=False, arch=None, ivy=0.0, pots=0.0, dormers=0)
    return replace(base, **changes)


def built(library, spec: HouseSpec, detail: int = 0, massing: bool = False) -> tuple[MeshBuilder, np.ndarray]:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
    build_building(frame, spec, Stream(3, 'annex'), massing=massing)
    return mesh, np.concatenate([p.positions for p in mesh.mesh().primitives])


def material_points(mesh: MeshBuilder, name: str) -> np.ndarray:
    parts = [p.positions for p in mesh.mesh().primitives if p.extras['material'] == name]
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def test_an_annex_stands_against_the_back_wall_under_the_main_eaves(library) -> None:
    _mesh, alone = built(library, plain())
    _mesh, annexed = built(library, plain(annex_depth=2.4, annex_span=0.6, annex_side=1))
    assert float(alone[:, 2].min()) > -DEPTH - 1.0
    assert -DEPTH - 3.7 < float(annexed[:, 2].min()) < -DEPTH - 2.3
    assert float(annexed[:, 1].max()) == float(alone[:, 1].max())                   # the main roof is the highest thing
    behind = annexed[annexed[:, 2] < -DEPTH - 1.2]
    assert float(behind[:, 1].max()) < 4.6                                          # the annex roof meets the wall below the eaves


def test_an_annex_stays_within_its_span_of_the_back_wall(library) -> None:
    _mesh, annexed = built(library, plain(annex_depth=2.4, annex_span=0.5, annex_side=1))
    behind = annexed[annexed[:, 2] < -DEPTH - 1.2]
    assert float(behind[:, 0].min()) > 7.0 * 0.5 - 0.5 and float(behind[:, 0].max()) < 7.0 + 0.5
    _mesh, left = built(library, plain(annex_depth=2.4, annex_span=0.5, annex_side=-1))
    behind = left[left[:, 2] < -DEPTH - 1.2]
    assert float(behind[:, 0].max()) < 7.0 * 0.5 + 0.5 and float(behind[:, 0].min()) > -0.5


def test_a_far_annex_is_a_box_and_a_roof(library) -> None:
    _mesh, annexed = built(library, plain(annex_depth=2.4, annex_span=0.6), detail=2, massing=True)
    assert float(annexed[:, 2].min()) < -DEPTH - 2.3


def test_the_annex_is_in_the_footprint(library) -> None:
    spec = BuildingSpec('x', 'house', plain(annex_depth=2.4, annex_span=0.6, annex_side=1), (0.0, 0.0), 0.0, 40.0, 0.3)
    main, annex = footprints(spec)
    assert float(annex[:, 1].min()) == -DEPTH - 2.4 and float(annex[:, 1].max()) == -DEPTH
    assert float(annex[:, 0].max()) == 7.0 and abs(float(annex[:, 0].min()) - 7.0 * 0.4) < 1e-6


def test_a_building_that_must_shrink_loses_its_annex_and_bay_first() -> None:
    spec = BuildingSpec('x', 'house', plain(annex_depth=2.4, annex_span=0.6, bay=0.3), (0.0, 0.0), 0.0, 40.0, 0.3)
    first = next(iter(_smaller(spec)))
    assert first.house.annex_depth == 0.0 and first.house.bay is None


def test_a_bay_window_projects_from_the_ground_floor_front(library) -> None:
    _mesh, flat = built(library, plain())
    _mesh, bayed = built(library, plain(bay=0.28))
    low = lambda pts: pts[(pts[:, 2] > 0.5) & (pts[:, 1] > 0.3) & (pts[:, 1] < 2.5)]  # noqa: E731 - the ground floor in front of the wall
    assert len(low(flat)) == 0 and len(low(bayed)) > 20
    assert float(low(bayed)[:, 0].max()) < 4.0


def test_a_bay_that_would_stand_on_the_door_is_left_out(library) -> None:
    _mesh, bayed = built(library, plain(bay=0.7, door_x=0.65))
    assert len(bayed[(bayed[:, 2] > 0.5) & (bayed[:, 1] > 0.3) & (bayed[:, 1] < 2.5)]) == 0


def test_a_recessed_doorway_sets_the_door_back_into_the_wall(library) -> None:
    stone = {'stone_storeys': 1, 'ground': 'stone'}
    flush, _ = built(library, plain(**stone))
    recessed, _ = built(library, plain(recess=0.8, **stone))
    assert float(material_points(recessed, 'door_oak')[:, 2].max()) < float(material_points(flush, 'door_oak')[:, 2].max()) - 0.3


def test_volumes_built_beside_the_main_block_do_not_repeat_the_annex_or_the_bay() -> None:
    spec = plain(annex_depth=2.4, bay=0.3, recess=0.8, cross_wing=0.4, cross_wing_proj=2.0, wing=0.4, wing_depth=3.0)
    for sub in (cross_wing_spec(spec), _wing_spec(spec)):
        assert sub.annex_depth == 0.0 and sub.bay is None and sub.recess == 0.0


def test_a_town_has_annexes_bays_and_recessed_doorways_that_stay_in_their_plots() -> None:
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.geometry import point_in_polygon
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(sample_plan(4, 230.0, 1300, 'fantasy', 2), RollingTerrain(104, relief=6.0))
    count = len(town.buildings)
    annexed = [b for b in town.buildings if b.house.annex_depth > 0.0]
    assert len(annexed) > 0.05 * count
    assert sum(b.house.bay is not None for b in town.buildings) > 0.05 * count
    assert sum(b.house.recess > 0.0 for b in town.buildings) > 0.02 * count
    for b in annexed[:40]:
        assert b.house.depth >= 4.0
        annex = footprints(b)[1]
        inside = annex + (annex.mean(axis=0) - annex) * 0.1                      # corners on the plot's edge are inside it
        assert all(point_in_polygon(p, b.plot.polygon) for p in inside)
