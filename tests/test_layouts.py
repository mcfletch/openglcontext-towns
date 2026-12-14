"""Street layouts, and buildings fitted to the lots they are given instead of dropped."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from openglcontext_towns.bin.town import sample_plan
from openglcontext_towns.biography import MIN_WIDTH, _smaller, footprints
from openglcontext_towns.blocks import Block
from openglcontext_towns.geometry import (
    distance_to_polyline,
    point_in_polygon,
    points_in_polygon,
    polygon_bounds,
)
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.plots import _merged, plots_for_block
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.town import Town
from openglcontext_towns.yards import dress_lot

from .test_town import small_plan


def town_of(style: str, seed: int = 7, layout: str = '') -> Town:
    plan = sample_plan(seed, 230.0, 1300, style, 0).with_world(layout=layout)
    return Town(plan, RollingTerrain(seed + 100, relief=4.0))


def test_the_italian_style_lays_streets_out_as_a_grid_and_the_others_in_rings() -> None:
    grid, radial = town_of('italian').streets, town_of('english').streets
    core = grid.core

    def straight(points: np.ndarray) -> bool:
        return float(distance_to_polyline(points, points[[0, -1]]).max()) < 0.5

    ways = [pts for _i, kind, pts in grid.lines if kind in ('main', 'street') and len(pts) > 6]
    assert sum(straight(p) for p in ways) >= 0.8 * len(ways)
    rings = [pts for _i, kind, pts in radial.lines
             if kind == 'street' and len(pts) > 4 and np.ptp(np.linalg.norm(pts - core, axis=1)) < 8.0 and np.linalg.norm(pts[0] - core) > 30.0]
    assert len(rings) >= 4


def test_a_layout_can_be_chosen_whatever_the_style() -> None:
    assert len(town_of('english', layout='grid').streets.lines) != len(town_of('english').streets.lines)
    assert town_of('english', layout='grid').streets.gates


def test_every_way_ends_on_another_or_at_the_wall() -> None:
    for style in ('english', 'italian'):
        net = town_of(style).streets
        loose = 0
        for i, _kind, pts in net.lines:
            for end in (pts[0], pts[-1]):
                others = [p for j, _k, p in net.lines if j != i]
                touches = any(float(distance_to_polyline(end[None, :], p)[0]) < 0.05 for p in others)
                wall = float(distance_to_polyline(end[None, :], np.vstack([net.boundary, net.boundary[:1]]))[0]) < 8.0
                loose += not (touches or wall)
        assert loose <= 0.1 * len(net.lines) + 2, style


def test_a_narrow_piece_of_frontage_is_taken_into_its_neighbour() -> None:
    assert _merged([0.0, 2.0, 10.0, 20.0]) == [0.0, 10.0, 20.0]
    assert _merged([0.0, 8.0, 10.0, 20.0]) == [0.0, 10.0, 20.0]           # into the shorter neighbour
    assert _merged([0.0, 6.0, 12.0]) == [0.0, 6.0, 12.0]


def test_a_block_is_built_on_from_both_sides() -> None:
    town = Town(small_plan(), RollingTerrain(3, relief=2.0))
    block = Block(np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 15.0], [0.0, 15.0]]), ['street', 'lane', 'street', 'lane'])
    plots = plots_for_block(block, town.fields, 1)
    sides = {round(float(p.front[0][1]) / 15.0) for p in plots if abs(p.front[0][1] - p.front[1][1]) < 1e-6}
    assert sides == {0, 1}
    assert sum(p.width for p in plots) > 0.7 * 120.0


def test_a_building_that_does_not_fit_its_lot_is_made_smaller_not_dropped() -> None:
    town = Town(small_plan(), RollingTerrain(3, relief=4.0))
    spec = next(b for b in town.buildings if b.house.wing > 0.0 or b.house.cross_wing > 0.0)
    versions = list(_smaller(spec, set_back=True))
    assert versions and versions[0].house.wing == 0.0 and versions[0].house.cross_wing == 0.0
    first, last = versions[0], versions[-1]
    assert last.house.width <= first.house.width and last.house.width >= MIN_WIDTH
    plot = spec.plot
    assert plot is not None
    for v in versions:
        assert all(point_in_polygon(p, plot.polygon) for shape in footprints(replace(v, house=replace(v.house, wing=0.0, cross_wing=0.0)))
                   for p in shape.mean(axis=0, keepdims=True)), v.id


def test_a_plot_cut_to_a_wedge_holds_a_narrower_house_at_one_end() -> None:
    town = Town(small_plan(), RollingTerrain(3, relief=5.0))
    narrowed = [b for b in town.buildings if b.plot is not None and b.house.width < b.plot.width - 0.7]
    assert narrowed
    assert all(b.house.width >= MIN_WIDTH - 1e-9 for b in narrowed)


def test_a_plot_with_no_building_is_a_fenced_yard_with_a_gate(library) -> None:
    town = Town(small_plan(), RollingTerrain(3, relief=2.0))
    built = {b.id for b in town.buildings}
    plot = next(p for p in town.plots if p.id not in built and p.width > 5.0 and p.depth > 5.0)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    dress_lot(mesh, plot, lambda x, z: 0.0, 1, 1)
    assert mesh.triangle_count() > 20
    points = np.concatenate([c.arrays()['positions'] for c in mesh.chunks.values()])[:, [0, 2]]
    front = np.array(plot.front)
    along = (front[1] - front[0]) / plot.width
    near_front = points[distance_to_polyline(points, front) < 0.5]
    across = (near_front - front[0]) @ along
    assert across.min() < 1.0 and across.max() > plot.width - 1.0           # the street side is fenced end to end
    middle = plot.width / 2
    assert not np.any(np.abs(across - middle) < 0.1) or len(across) > 20      # with a gap, not a solid run


def test_a_river_has_a_street_along_each_bank_and_no_street_ends_in_the_water() -> None:
    river = np.array([[-420.0, 110.0], [-200.0, 70.0], [-40.0, 80.0], [120.0, 45.0], [300.0, 75.0], [450.0, 25.0]])
    terrain = RollingTerrain(105, relief=3.0, river=river, river_width=10.0)
    for style in ('italian', 'english'):
        town = Town(sample_plan(5, 230.0, 1300, style, 0), terrain)
        quays = [pts for ident, _k, pts in town.streets.lines if ident.startswith('quay')]
        assert {i[-1] for i, _k, _p in town.streets.lines if i.startswith('quay')} == {'l', 'r'}, style
        for pts in quays:
            assert not terrain.water(pts[:, 0], pts[:, 1]).any()
        for _i, _k, pts in town.streets.lines:
            assert not terrain.water(pts[[0, -1], 0], pts[[0, -1], 1]).any(), style


def test_a_block_with_little_built_on_it_is_a_square() -> None:
    town = town_of('fantasy', seed=4)
    assert town.squares
    built: dict[str, float] = {}
    for b in town.buildings:
        if b.plot is not None:
            built[b.plot.block] = built.get(b.plot.block, 0.0) + b.house.width * b.house.depth
    for block in town.squares:
        assert block.area >= town.SQUARE_AREA and built.get(block.id, 0.0) <= town.SQUARE_BUILT * block.area
    assert all(block.id not in {b.plot.block for b in town.buildings if b.plot is not None and b.house.width * b.house.depth > 0.2 * block.area}
               for block in town.squares)


def test_a_square_is_paved_to_a_kerb_with_something_in_the_middle(library) -> None:
    from openglcontext_towns.yards import block_square
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    outline = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 15.0], [0.0, 15.0]])
    block_square(mesh, outline, lambda x, z: 0.0, 1, 0)
    assert {'flagstone', 'stone_dark'} <= set(mesh.chunks)
    paving = mesh.chunks['flagstone'].arrays()['positions']
    assert paving[:, 0].min() >= 0.0 and paving[:, 0].max() <= 20.0 and np.allclose(paving[:, 1], paving[0, 1])
    assert mesh.triangle_count() > 80                                          # the middle, benches and a lamp as well


def test_nothing_is_fenced_across_a_public_square(library) -> None:
    from openglcontext_towns.geometry import centroid
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    town = Town(sample_plan(4, 230.0, 1300, 'fantasy', 0), RollingTerrain(104, relief=6.0))
    geometry = TownGeometry(town, library)
    assert town.squares
    middle = centroid(town.squares[0].polygon)
    assert geometry._in_square(middle) and not geometry._in_square(middle + np.array([400.0, 400.0]))


def test_no_square_is_paved_over_a_river() -> None:
    """A block the river runs through is not a square: the paving would cover the water."""
    river = np.array([[-420.0, 110.0], [-200.0, 70.0], [-40.0, 80.0], [120.0, 45.0], [300.0, 75.0], [450.0, 25.0]])
    plan = sample_plan(4, 230.0, 1300, 'fantasy', 2)
    town = Town(plan, RollingTerrain(104, relief=3.0, river=river, river_width=14.0))
    assert town.squares
    for block in town.squares:
        x0, z0, x1, z1 = polygon_bounds(block.polygon)
        gx, gz = np.meshgrid(np.arange(x0, x1, 1.5), np.arange(z0, z1, 1.5))
        points = np.stack([gx.ravel(), gz.ravel()], axis=1)
        inside = points[points_in_polygon(points, block.polygon)]
        assert not town.terrain.water(inside[:, 0], inside[:, 1]).any(), block.id
