"""The close assembled: its nodes, door pairs, extras, colliders, level-of-detail chains and views, and the ground under it."""
import json
import math
import struct

import numpy as np
import pytest
from OpenGLContext.loaders.gltf.writer import SceneNode, camera_node, write_glb

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.heroes.cathedral.site import Rect, SitePlan
from openglcontext_towns.heroes.cathedral.yard_build import BED_COLLIDER, VIEWS, build_yard, coverage
from openglcontext_towns.heroes.cathedral.yard_ground import LAYERS, ground_model, ground_pieces
from openglcontext_towns.heroes.cathedral.yard_plan import YardPlan, spot_rect


@pytest.fixture(scope='module')
def built(hero_lib):
    return build_yard(hero_lib, MaterialCache(hero_lib), SitePlan())


@pytest.fixture(scope='module')
def plan():
    return YardPlan()


def walk(nodes):
    for node in nodes:
        yield node
        yield from walk(node.children)
        yield from walk(node.lod)


class TestTheNodes:
    def test_no_model_the_plan_places_is_missing(self, built):
        assert built.missing == []

    def test_every_node_has_a_unique_name(self, built):
        names = [n.name for n in built.nodes]
        assert len(names) == len(set(names))

    def test_there_is_a_node_for_the_ground_every_piece_every_spot_every_collider_and_four_door_nodes(self, built, plan):
        fences = sum(len(f.pieces()) for f in plan.fences)
        bays = sum(1 for p in plan.wall if p.name.startswith('yard_wall_bay'))
        expected = 1 + len(plan.wall) + bays + 4 + fences + len(plan.all_spots()) + len(plan.beds) + 1
        assert len(built.nodes) == expected

    def test_the_ground_is_one_node_named_for_it(self, built):
        assert built.named['yard-ground'].mesh is not None and built.named['yard-ground'].lod == []

    def test_models_are_shared_between_the_nodes_that_place_them(self, built):
        meshes = [id(n.mesh) for n in built.nodes if (n.name or '').startswith('yard-hen-')]
        assert len(meshes) >= 3
        hens = [n for n in built.nodes if (n.name or '').startswith('yard-hen-') and 'house' not in (n.name or '')]
        assert hens and len({id(n.mesh) for n in hens}) < len(hens)

    def test_every_placed_model_carries_its_coarser_levels(self, built):
        for node in built.nodes:
            name = node.name or ''
            if name.startswith(('yard-bench-stone', 'yard-well', 'yard-wall-bay', 'yard-tree', 'yard-hen-house', 'yard-bed')) and 'collider' not in name:
                assert len(node.lod) == 2 and node.lod_coverage is not None and len(node.lod_coverage) == 3, name

    def test_coverage_figures_fall_as_the_level_coarsens(self, built):
        for node in built.nodes:
            if node.lod_coverage:
                c = node.lod_coverage
                assert c[0] >= c[1] >= c[2] == 0.0, node.name


class TestWhatAGameReads:
    def test_the_named_props_are_there(self, built):
        props = {dict(p.extras).get('prop') for p in built.placements}
        assert {'hen_house', 'well', 'fountain', 'apple_tree', 'vegetable_bed', 'rain_barrel', 'washing_line', 'woodpile', 'compost', 'bench', 'hen', 'rooster', 'chick',
                'beehives', 'chopping_block'} <= props

    def test_beds_say_which_crop_grows_in_them(self, built):
        crops = {dict(p.extras).get('crop') for p in built.placements if p.name.startswith('yard_bed')}
        assert len(crops) == 6

    def test_water_and_seats_are_marked(self, built):
        assert any(dict(p.extras).get('water') for p in built.placements if p.name == 'yard_well')
        assert all(dict(p.extras).get('seat') for p in built.placements if p.name == 'yard_bench_stone')


class TestTheDoors:
    def test_the_gate_is_a_pair_of_nodes_the_closed_one_shown(self, built):
        closed, opened = built.named['yard-gate-closed'], built.named['yard-gate-open']
        assert closed.visible and not opened.visible
        assert [c.name for c in closed.children] == ['yard-gate-closed-west', 'yard-gate-closed-east']

    def test_the_gate_can_be_built_open(self, hero_lib):
        part = build_yard(hero_lib, MaterialCache(hero_lib), SitePlan(), gate_open=True)
        assert part.named['yard-gate-open'].visible and not part.named['yard-gate-closed'].visible

    def test_the_postern_is_a_pair_too(self, built):
        assert built.named['yard-postern-closed'].visible and not built.named['yard-postern-open'].visible

    def test_only_the_shown_state_of_a_leaf_collides(self, built):
        shut = built.named['yard-gate-closed'].children[0].extras or {}
        opened = built.named['yard-gate-open'].children[0].extras or {}
        assert shut.get('OGLC_collides', True) is True and opened.get('OGLC_collides') is False

    def test_each_leaf_stands_at_its_jamb(self, built, plan):
        gate = plan.gate
        west, east = built.named['yard-gate-closed'].children
        assert west.translation[0] == pytest.approx(gate.x - 1.3) and east.translation[0] == pytest.approx(gate.x + 1.3)
        assert west.translation[2] == pytest.approx(gate.z)


class TestColliders:
    def test_wall_bays_are_drawn_without_colliding_and_a_box_collides_for_each(self, built, plan):
        bays = [n for n in built.nodes if (n.name or '').startswith('yard-wall-bay')]
        boxes = [n for n in built.nodes if (n.name or '').startswith('yard-wall-collider')]
        assert len(bays) == len(boxes) > 20
        assert all((n.extras or {}).get('OGLC_collides') is False for n in bays)
        assert all((n.extras or {}).get('OGLC_castsShadow') is False for n in boxes)

    def test_the_beds_are_drawn_without_colliding_over_a_box_below_the_soil(self, built):
        beds = [n for n in built.nodes if (n.name or '').startswith('yard-bed') and not (n.name or '').endswith('collider')]
        boxes = [n for n in built.nodes if (n.name or '').startswith('yard-bed') and (n.name or '').endswith('-collider')]
        assert len(beds) == len(boxes) == 22
        assert all(n.scale[1] == BED_COLLIDER and n.scale[1] < 0.25 for n in boxes)

    def test_the_tree_is_drawn_without_colliding_over_a_trunk_column(self, built):
        tree = built.named['yard-tree']
        assert (tree.extras or {}).get('OGLC_collides') is False
        assert any(n.name == 'yard-tree-trunk-collider' for n in built.nodes)

    def test_birds_are_passed_through_and_the_well_is_solid(self, built):
        hens = [n for n in built.nodes if (n.name or '').startswith('yard-hen-') and 'house' not in (n.name or '')]
        assert all((n.extras or {}).get('OGLC_collides') is False for n in hens)
        well = next(n for n in built.nodes if (n.name or '').startswith('yard-well'))
        assert (well.extras or {}).get('OGLC_collides', True) is True


@pytest.fixture(scope='module')
def ground(hero_lib):
    return ground_model(hero_lib)


class TestTheGround:
    def test_it_is_one_level_below_the_ground_plane_except_the_kerbs(self, ground):
        low, high = ground.bounds()
        assert low[1] >= min(LAYERS) - 1e-6 and high[1] <= 0.06

    def test_it_spans_the_close(self, ground):
        low, high = ground.bounds()
        close = SitePlan().close
        assert low[0] == pytest.approx(close.x0, abs=0.5) and high[0] == pytest.approx(close.x1, abs=0.5)
        assert high[2] == pytest.approx(close.z0, abs=0.5) and low[2] == pytest.approx(close.z1, abs=0.5)

    def test_nothing_is_drawn_under_the_range(self, ground):
        rng = SitePlan().range
        for prim in ground.levels[0].primitives:
            p = np.asarray(prim.positions)
            inside = (p[:, 0] > rng.x0 + 0.05) & (p[:, 0] < rng.x1 - 0.05) & (p[:, 2] < rng.z0 - 0.05) & (p[:, 2] > rng.z1 + 0.05)
            assert not inside.any(), prim.extras

    def test_the_blocks_of_lawn_leave_out_exactly_the_range_and_its_walk(self, plan):
        site = plan.site
        blocks = [r for rects in ground_pieces(plan).values() for r in rects]
        for r in blocks:
            assert not r.overlaps(site.range) and not r.overlaps(site.walk)
        close_area = site.close.width * site.close.depth
        left_out = (site.range.width + site.walk.width) * site.range.depth
        assert sum(r.width * r.depth for r in blocks) == pytest.approx(close_area - left_out, rel=1e-6)

    def test_every_material_it_uses_is_in_the_library(self, ground, hero_lib):
        used = {p.extras['material'] for p in ground.levels[0].primitives}
        assert [m for m in used if m not in hero_lib] == []

    def test_every_standing_spot_is_over_ground(self, plan):
        site = plan.site
        blocks = [r for rects in ground_pieces(plan).values() for r in rects] + [site.walk, site.cross_walk]
        for spot in plan.all_spots():
            r = spot_rect(spot)
            assert any(r.within(Rect(b.x0 - 0.01, b.x1 + 0.01, b.z0 + 0.01, b.z1 - 0.01)) for b in blocks), spot.name


class TestTheViews:
    def test_every_view_is_named_for_the_close_and_unique(self):
        names = [v.name for v in VIEWS]
        assert len(names) == len(set(names)) and all(n.startswith('yard-') for n in names)
        assert {'yard-gate', 'yard-garth', 'yard-garden', 'yard-poultry', 'yard-aerial', 'yard-forecourt', 'yard-woodyard'} <= set(names)

    def test_walking_views_stand_at_eye_height_in_the_close_or_on_the_plaza(self):
        close = SitePlan().close
        for v in VIEWS:
            if v.name == 'yard-aerial':
                assert v.eye[1] > 20.0
            else:
                assert 1.3 <= v.eye[1] <= 2.0 and close.x0 - 1.0 <= v.eye[0] <= close.x1 and v.eye[2] > close.z1, v.name

    def test_each_view_looks_at_something_inside_the_close(self):
        close = SitePlan().close
        for v in VIEWS:
            assert close.x0 <= v.target[0] <= close.x1 and close.z1 <= v.target[2] <= close.z0, v.name

    def test_a_view_does_not_start_inside_a_model(self, plan):
        for v in VIEWS:
            if v.name == 'yard-aerial':
                continue
            for spot in plan.all_spots():
                assert not spot_rect(spot).contains(v.eye[0], v.eye[2], -0.3), (v.name, spot.name)


class TestTheFile:
    def test_the_part_writes_as_a_glb_with_its_cameras(self, built, tmp_path):
        cameras = [camera_node(v.name, v.eye, v.target, yfov=math.radians(v.fov_degrees)) for v in VIEWS]
        path = tmp_path / 'yard.glb'
        write_glb([SceneNode(name='close', children=built.nodes), *cameras], path=str(path))
        data = path.read_bytes()
        length = struct.unpack('<I', data[12:16])[0]
        document = json.loads(data[20:20 + length])
        names = {n.get('name') for n in document['nodes']}
        assert {'yard-gate-closed', 'yard-gate-open', 'yard-ground', 'yard-tree'} <= names
        assert len(document['cameras']) == len(VIEWS)
        assert 'MSFT_lod' in document.get('extensionsUsed', [])


class TestCoverage:
    def test_a_nearer_changeover_asks_for_a_bigger_share_of_the_window(self):
        a = coverage(1.0, 20.0, 60.0)
        assert a[0] > a[1] > 0.0 and a[2] == 0.0
        assert coverage(1.0, 10.0, 60.0)[0] > a[0]
