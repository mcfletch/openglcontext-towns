"""The boxes of space the river's water can be seen from."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.reflectionzones import CELL, reflection_zones, water_view_boxes

BOUNDS = (-120.0, -120.0, 120.0, 120.0)
WALKING = [(0.0, 4.5)]


def _flat(x, z):
    return np.zeros_like(x, dtype='f8')


def _trench(x, z):
    """Open ground cut by a trench 4 m deep and 10 m wide along x."""
    return np.where(np.abs(z) < 5.0, -4.0, 0.0).astype('f8')


def _course():
    """The river at the bottom of the trench: points (x, y, z) and the widths across."""
    xs = np.linspace(-150.0, 150.0, 41)
    return np.column_stack([xs, np.full_like(xs, -3.5), np.zeros_like(xs)]), np.full(len(xs), 8.0)


def _covered(view, x, z):
    i, j = int((x - view.origin[0]) // view.cell), int((z - view.origin[1]) // view.cell)
    return bool(view.cells[i, j])


def test_open_ground_beside_the_river_sees_it_and_ground_out_of_reach_does_not() -> None:
    view = water_view_boxes(_flat, (_course()[0] + [0, 3.5, 0], _course()[1]), BOUNDS, reach=60.0, bands=WALKING)
    assert _covered(view, 0.0, 20.0)
    assert not _covered(view, 0.0, 100.0)


def test_a_viewer_back_from_the_lip_of_a_trench_cannot_see_the_water_in_it() -> None:
    view = water_view_boxes(_trench, _course(), BOUNDS, reach=100.0, bands=WALKING)
    assert _covered(view, 0.0, 7.0)                    # at the lip, looking down
    assert not _covered(view, 0.0, 60.0)               # an eye at 1.7 m over level ground sees only the far bank's top


def test_a_viewer_high_enough_sees_the_water_over_the_lip() -> None:
    low = water_view_boxes(_trench, _course(), BOUNDS, reach=100.0, bands=WALKING)
    high = water_view_boxes(_trench, _course(), BOUNDS, reach=100.0, bands=[(12.0, 30.0)])
    assert not _covered(low, 0.0, 60.0) and _covered(high, 0.0, 60.0)


def test_a_building_between_the_viewer_and_the_river_hides_it() -> None:
    surface = (_course()[0] + [0, 3.5, 0], _course()[1])
    wall = (np.array([[-150.0, 10.0], [150.0, 10.0], [150.0, 14.0], [-150.0, 14.0]]), 9.0)
    open_view = water_view_boxes(_flat, surface, BOUNDS, reach=100.0, bands=WALKING)
    walled = water_view_boxes(_flat, surface, BOUNDS, footprints=[wall], reach=100.0, bands=WALKING)
    assert _covered(open_view, 0.0, 40.0) and not _covered(walled, 0.0, 40.0)
    assert _covered(walled, 0.0, 3.0)                  # the near side of the wall still sees it


def test_the_boxes_cover_the_squares_found_and_no_more() -> None:
    view = water_view_boxes(_trench, _course(), BOUNDS, reach=100.0, bands=WALKING)
    painted = np.zeros_like(view.cells)
    for box in view.boxes:
        if box.low[1] > 3.0:
            continue
        i0, j0 = int(round((box.low[0] - view.origin[0]) / CELL)), int(round((box.low[2] - view.origin[1]) / CELL))
        i1, j1 = int(round((box.high[0] - view.origin[0]) / CELL)), int(round((box.high[2] - view.origin[1]) / CELL))
        painted[i0:i1, j0:j1] = True
    assert (painted == view.cells).all()
    assert len(view.boxes) < view.cells.size / 4         # runs are merged into few boxes


def test_a_box_reaches_from_below_the_ground_to_above_the_viewer() -> None:
    view = water_view_boxes(_trench, _course(), BOUNDS, reach=100.0, bands=WALKING)
    walking = [box for box in view.boxes if box.low[1] < 0.0 and box.high[1] < 10.0]
    assert walking and all(box.low[1] <= -4.0 - 0.0 and box.high[1] >= 4.5 for box in walking)


def test_the_zones_name_the_mirrors_and_one_covers_the_sky_over_the_extent() -> None:
    from OpenGLContext.loaders.gltf.writer import SceneNode
    mirror = SceneNode(name='river-0')
    view = water_view_boxes(_trench, _course(), BOUNDS, reach=100.0, bands=WALKING)
    zones = reflection_zones(view, [mirror], BOUNDS, ground_top=6.0)
    assert len(zones) == len(view.boxes) + 1 and all(zone.mirrors == (mirror,) for zone in zones)
    sky = zones[-1]
    assert sky.name == 'water-sky' and sky.translation[1] - sky.shape['box']['size'][1] / 2 == pytest.approx(6.0 + 30.0)


def test_a_towns_river_stretches_reflect_only_for_a_viewer_in_the_zones_written_with_them() -> None:
    from OpenGLContext.loaders import gltf
    from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb
    from OpenGLContext.scenegraph.zone import MIRRORS

    from openglcontext_towns.engine import river_meshes
    from openglcontext_towns.plan import Feature, TownPlan, World
    from openglcontext_towns.reflectionzones import town_water_zones
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    river = np.array([[-300.0, 40.0], [-100.0, 30.0], [100.0, 50.0], [300.0, 35.0]])
    terrain = RollingTerrain(3, relief=2.0, river=river, river_width=14.0)
    plan = TownPlan(world=World(seed=4, radius=100.0)).with_feature(Feature('m', 'market', (0.0, -60.0), size=(30.0, 22.0)))
    town = Town(plan, terrain)
    stretches = [SceneNode(mesh=sheet, name='river-%d' % k) for k, sheet in enumerate(river_meshes(terrain, (-300.0, -300.0, 300.0, 300.0)))]
    zones = town_water_zones(town, terrain, 150.0, stretches)
    assert stretches and len(zones) > 1
    scene = gltf.load_gltf(write_glb([*stretches, *zones]))
    named = [zone.setting(MIRRORS).nodes for zone in scene.zones]
    assert all(len(nodes) == len(stretches) for nodes in named)


def test_a_terrain_with_no_river_has_no_zones() -> None:
    from openglcontext_towns.plan import TownPlan, World
    from openglcontext_towns.reflectionzones import town_water_zones
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    terrain = RollingTerrain(3, relief=2.0)
    assert town_water_zones(Town(TownPlan(world=World(seed=4, radius=100.0)), terrain), terrain, 100.0, [object()]) == []  # type: ignore[list-item]  # the mirrors are not read


def test_the_streamed_apron_carries_the_zones_its_river_reflects_in(library) -> None:
    from OpenGLContext.scenegraph.basenodes import Zone, ZoneMirrors

    from openglcontext_towns.plan import Feature, TownPlan, World
    from openglcontext_towns.streaming import TownTiles
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town
    river = np.array([[-300.0, 40.0], [-100.0, 30.0], [100.0, 50.0], [300.0, 35.0]])
    terrain = RollingTerrain(3, relief=2.0, river=river, river_width=14.0)
    plan = TownPlan(world=World(seed=4, radius=100.0)).with_feature(Feature('m', 'market', (0.0, -60.0), size=(30.0, 22.0)))
    tiles = TownTiles(TownGeometry(Town(plan, terrain), library), library, cell=48.0)
    scene, _ = tiles.generate(tiles.APRON)
    zones = [z for child in scene.group.children for z in getattr(child, 'children', []) if isinstance(z, Zone)]
    from openglcontext_towns.engine import river_meshes
    stretches = len(river_meshes(terrain, tiles._water_bounds(tiles.APRON)))
    drawn = [c for c in scene.group.children if getattr(c, 'geometry', None) is not None]
    assert zones and stretches
    assert isinstance(zones[0].settings[0], ZoneMirrors)
    for zone in zones:
        named = list(zone.settings[0].nodes)
        assert len(named) == stretches and all(any(n is c for c in drawn) for n in named)
