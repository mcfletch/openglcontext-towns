"""What a camera draws of the site: from inside the church only what a doorway looks out on, and in the nunnery the floor it stands on."""
import json
import struct

import numpy as np
import pytest
from opengl_extrusions import Mesh, Primitive
from OpenGLContext.loaders.gltf.loader import load_gltf
from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb
from OpenGLContext.passes.zonelayers import hidden_nodes
from OpenGLContext.scenegraph.pbrmesh import PBRMesh
from OpenGLContext.scenegraph.zone import Zone, placed_zones

from openglcontext_towns.heroes.cathedral import (
    apse_exterior,
    exterior_bay,
    inside_floor,
    nunnery_inside,
    tower,
    west_front,
)
from openglcontext_towns.heroes.cathedral.build import build_cathedral
from openglcontext_towns.heroes.cathedral.modelops import merged_model
from openglcontext_towns.heroes.cathedral.nunnery_plan import GROUND, UPPER, NunneryPlan
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.sight import (
    BEYOND,
    CLOISTER,
    SECTORS,
    WEST,
    _matrix,
    inside_shapes,
    node_bounds,
    reaching_in,
    sector_of,
)
from openglcontext_towns.heroes.cathedral.site import SitePlan
from openglcontext_towns.heroes.model import Model, build_model

NAVE = (0.0, 1.7, -2.6)
#: Places a camera stands inside the church.
INSIDE = (NAVE, (0.0, 1.7, -39.0), (0.0, 2.0, -49.0), (7.2, 7.6, -22.0), (-8.6, 1.7, -20.0), (8.8, 1.7, -31.9), (0.0, 1.7, -1.7), (0.0, 15.0, -20.0))
OUTSIDE_THE_CHURCH = ('bay-north-3', 'bay-south-3', 'bay-south-5', 'buttress-south-2', 'buttress-south-5', 'roof-4', 'apse-exterior', 'aisle-end-north', 'west-front', 'tower-south', 'tower-north',
                      'nunnery-exterior', 'nunnery-walk', 'nunnery-standin', 'yard-ground', 'yard-fountain-79', 'yard-hen-house-94', 'yard-tree')


@pytest.fixture(scope='module')
def glb(hero_lib):
    return write_glb([build_cathedral(hero_lib, style='gothic').root])


@pytest.fixture(scope='module')
def document(glb):
    length = struct.unpack('<I', glb[12:16])[0]
    return json.loads(glb[20:20 + length])


class Walkthrough:
    """The loaded document asked what a camera draws, by the engine's own rule for zones."""

    def __init__(self, glb, document):
        self.scene = load_gltf(glb, base_url='http://example/cathedral.glb')
        self.document = document
        self.index = {node['name']: i for i, node in enumerate(document['nodes']) if node.get('name')}

    def _walk(self, opened, skip):
        """``(index, world translation)`` of every node reached from the root through shown nodes, none of them in ``skip``."""
        nodes = self.document['nodes']
        todo = [(i, np.zeros(3)) for i in self.document['scenes'][0]['nodes']]
        while todo:
            i, base = todo.pop()
            node = nodes[i]
            name = node.get('name', '')
            shown = node.get('extensions', {}).get('KHR_node_visibility', {}).get('visible', True)
            door, _, state = name.rpartition('-')
            if state in ('open', 'closed') and door:
                shown = (state == 'open') == (door in opened)
            if not shown or i in skip:
                continue
            at = base + np.asarray(node.get('translation', (0.0, 0.0, 0.0)))
            yield i, at
            todo += [(k, at) for k in node.get('children', [])]

    def drawn(self, point, opened=()):
        """The names of the nodes with a mesh that a camera at ``point`` draws, with the doors named in ``opened`` standing open."""
        found = []
        for i, at in self._walk(opened, ()):
            if 'OGLC_zone' in self.document['nodes'][i].get('extensions', {}):
                zone = next(c for c in self.scene.node_transforms[i].children if isinstance(c, Zone))
                matrix = np.eye(4)
                matrix[3, :3] = at
                found.append((zone, matrix))
        placed = placed_zones(found)
        hidden = hidden_nodes(placed, lambda: {zone: zone.weight(point) for zone in placed})
        skip = {i for i, transform in self.scene.node_transforms.items() if transform in hidden}
        nodes = self.document['nodes']
        return {nodes[i].get('name') for i, _ in self._walk(opened, skip) if 'mesh' in nodes[i]}


@pytest.fixture(scope='module')
def walkthrough(glb, document):
    return Walkthrough(glb, document)


def parents(document):
    return {child: i for i, node in enumerate(document['nodes']) for child in node.get('children', [])}


def parent_name(document, name):
    index = next(i for i, n in enumerate(document['nodes']) if n.get('name') == name)
    parent = parents(document).get(index)
    return None if parent is None else document['nodes'][parent].get('name')


def named(document, name):
    return next(node for node in document['nodes'] if node.get('name') == name)


class TestWhichDoorwaySeesAThing:
    @pytest.mark.parametrize('low, high, sector', [
        ((-11.0, 0.0, -34.0), (-9.0, 10.0, -30.0), BEYOND),     # the north flank
        ((-3.0, 0.0, -1.0), (3.0, 5.0, 0.4), WEST),             # before the great doors
        ((20.0, 0.0, -33.0), (21.0, 1.0, -31.0), CLOISTER),     # across the garth from the cloister door
        ((10.0, 0.0, -12.0), (11.0, 2.0, -10.0), BEYOND),       # against the church wall, far along from the cloister door
        ((42.0, 0.0, -34.0), (44.0, 2.0, -30.0), BEYOND),       # behind the nunnery range
        ((42.0, 0.0, -34.0), (44.0, 25.0, -30.0), CLOISTER),    # behind the range and taller than it
        ((30.0, 0.0, -61.0), (31.0, 2.0, -59.0), CLOISTER),     # past the south end of the range
    ])
    def test_a_thing_belongs_to_the_doorway_that_looks_out_on_it(self, low, high, sector):
        assert sector_of(low, high, SitePlan()) == sector

    def test_the_bounds_of_a_node_include_its_turn_and_its_children(self):
        mesh = PBRMesh(positions=np.array([(1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 1.0, 0.0)], dtype='f4'), indices=np.array([0, 1, 2], dtype='u4'))
        child = SceneNode(mesh=mesh, translation=(0.0, 0.0, 5.0))
        node = SceneNode(children=[child], translation=(10.0, 0.0, 0.0), rotation=(0.0, 1.0, 0.0, 0.0))
        low, high = node_bounds(node)
        assert low == pytest.approx((8.0, 0.0, -5.0)) and high == pytest.approx((9.0, 1.0, -5.0))

    def test_a_node_with_nothing_to_draw_has_no_bounds(self):
        assert node_bounds(SceneNode(name='marker', translation=(1.0, 2.0, 3.0))) is None


class TestTheShapesOfTheInside:
    def test_they_lie_within_the_walls(self):
        plan = CathedralPlan()
        for label, centre, shape in inside_shapes(plan):
            if shape['type'] == 'box':
                sx, _sy, sz = shape['box']['size']
            else:
                sx = sz = 2.0 * shape['cylinder']['radiusBottom']
            assert abs(centre[0]) + sx / 2.0 <= plan.aisle_x + 1e-6, label
            assert centre[2] + sz / 2.0 <= -plan.west_wall + 1e-6, label
            assert centre[2] - sz / 2.0 >= plan.apse_centre[1] - plan.apse_radius - 1e-6, label


class TestFromInsideTheChurch:
    @pytest.mark.parametrize('point', INSIDE)
    def test_nothing_outside_the_walls_is_drawn_while_the_doors_are_shut(self, walkthrough, point):
        drawn = walkthrough.drawn(point)
        assert not set(OUTSIDE_THE_CHURCH) & drawn
        assert 'plaza' in drawn and 'floor' in drawn

    @pytest.mark.parametrize('point', INSIDE)
    def test_the_windows_and_the_shadow_of_the_walls_stand_in(self, walkthrough, point):
        drawn = walkthrough.drawn(point)
        assert {'sight-windows-%s' % s for s in SECTORS} <= drawn
        assert {'sight-shadow-%s' % s for s in SECTORS} <= drawn

    def test_the_cloister_door_open_shows_the_close_and_nothing_on_the_other_sides(self, walkthrough):
        drawn = walkthrough.drawn(NAVE, opened=('cloister-door',))
        assert {'bay-south-5', 'buttress-south-5', 'nunnery-exterior', 'nunnery-walk', 'yard-ground', 'yard-fountain-79'} <= drawn
        assert not {'bay-north-3', 'apse-exterior', 'west-front', 'yard-hen-house-94'} & drawn
        assert 'sight-windows-cloister' not in drawn and 'sight-shadow-cloister' not in drawn
        assert {'sight-windows-beyond', 'sight-windows-west'} <= drawn

    @pytest.mark.parametrize('door', ['great-door', 'wicket'])
    def test_a_west_door_open_shows_the_west_front_and_not_the_close(self, walkthrough, door):
        drawn = walkthrough.drawn(NAVE, opened=(door,))
        assert {'west-front', 'tower-south', 'tower-north', 'statue-portal-1'} <= drawn
        assert not {'bay-north-3', 'nunnery-exterior', 'yard-ground'} & drawn
        assert 'sight-windows-west' not in drawn and 'sight-windows-cloister' in drawn

    def test_a_camera_in_a_doorway_draws_everything_outside(self, walkthrough):
        drawn = walkthrough.drawn((9.4, 1.7, -31.9), opened=('cloister-door',))
        assert set(OUTSIDE_THE_CHURCH) <= drawn

    @pytest.mark.parametrize('point', [(0.0, 1.7, 30.0), (20.0, 1.7, -31.9), (-30.0, 10.0, -30.0), (0.0, 9.0, -70.0), (0.0, 40.0, -25.0)])
    def test_outdoors_every_wall_is_drawn_and_nothing_stands_in(self, walkthrough, point):
        drawn = walkthrough.drawn(point)
        assert set(OUTSIDE_THE_CHURCH) <= drawn
        assert not [name for name in drawn if name.startswith('sight-')]


class TestHowTheDocumentHoldsIt:
    @pytest.mark.parametrize('name, wrapper', [
        ('bay-north-3', 'sight-exterior-beyond'), ('apse-exterior', 'sight-exterior-beyond'), ('roof-4', 'sight-exterior-beyond'), ('bell', 'sight-exterior-beyond'),
        ('west-front', 'sight-exterior-west'), ('tower-north', 'sight-exterior-west'), ('statue-portal-6', 'sight-exterior-west'),
        ('bay-south-5', 'sight-exterior-cloister'), ('buttress-south-5', 'sight-exterior-cloister'), ('buttress-south-6', 'sight-exterior-cloister'),
        ('nunnery-exterior', 'sight-close-cloister'), ('nunnery-standin', 'sight-close-cloister'), ('nunnery-west-door-library-leaf', 'sight-close-cloister'),
        ('nunnery-door-closed', 'sight-close-beyond'), ('nunnery-door-lantern', 'sight-close-beyond'), ('nunnery-east-door-kitchen-1-leaf', 'sight-close-beyond'),
        ('yard-ground', 'sight-close-cloister'), ('yard-fountain-79', 'sight-close-cloister'), ('yard-hen-house-94', 'sight-close-beyond'),
    ])
    def test_everything_outside_is_gathered_by_the_doorway_that_sees_it(self, document, name, wrapper):
        assert parent_name(document, name) == wrapper

    def test_nothing_outside_is_left_loose_at_the_root(self, document):
        root = named(document, 'silver-huntress')
        loose = {document['nodes'][i]['name'] for i in root['children'] if 'mesh' in document['nodes'][i] or 'children' in document['nodes'][i]}
        assert {name for name in loose if not name.startswith('sight-')} == {
            'plaza', 'church-exterior', 'church-interior', 'church-standin', 'great-door-closed', 'great-door-open', 'cloister-door-closed', 'cloister-door-open',
            'nunnery-ground', 'nunnery-upper'}

    @pytest.mark.parametrize('sector, door', [(BEYOND, 'silver-huntress'), (WEST, 'wicket-closed'), (CLOISTER, 'cloister-door-closed')])
    def test_a_sectors_zones_and_stand_in_are_in_force_while_its_doors_are_shut(self, document, sector, door):
        assert parent_name(document, 'sight-within-%s' % sector) == door
        for label, _centre, _shape in inside_shapes(CathedralPlan()):
            for end in ('hide', 'show'):
                assert parent_name(document, 'sight-%s-%s-%s' % (sector, label, end)) == door

    def test_the_stand_ins_are_walked_through_and_the_shadow_is_not_seen(self, document):
        for sector in SECTORS:
            assert named(document, 'sight-windows-%s' % sector)['extras']['OGLC_collides'] is False
            shadow = named(document, 'sight-shadow-%s' % sector)['extras']
            assert shadow['OGLC_collides'] is False and shadow['OGLC_shadowOnly'] is True


def triangles(model):
    """Each triangle of the finest level as ``(material, corners)``, whatever order the corners are in."""
    out = set()
    for p in model.levels[0].primitives:
        points = np.round(np.asarray(p.positions, dtype='f8'), 3)
        for triple in np.asarray(p.indices).reshape(-1, 3):
            out.add((p.extras['material'], tuple(sorted(tuple(points[k]) for k in triple))))
    return out


PLAN = CathedralPlan()
PARTS = [
    ('bay', lambda f: exterior_bay.build_bay_side(f, PLAN), lambda f: exterior_bay.build_bay_openings(f, PLAN)),
    ('door bay', lambda f: exterior_bay.build_bay_side(f, PLAN, door=True), lambda f: exterior_bay.build_bay_openings(f, PLAN, door=True)),
    ('tower bay', lambda f: exterior_bay.build_bay_side(f, PLAN, tower=True), lambda f: exterior_bay.build_bay_openings(f, PLAN, tower=True)),
    ('apse', lambda f: apse_exterior.build_apse_exterior(f, PLAN), lambda f: apse_exterior.build_apse_openings(f, PLAN)),
    ('aisle end', lambda f: apse_exterior.build_aisle_ends(f, PLAN), lambda f: apse_exterior.build_aisle_end_openings(f, PLAN)),
    ('west front', lambda f: west_front.build_west_front(f, PLAN), lambda f: west_front.build_west_openings(f, PLAN)),
    ('tower', lambda f: tower.build_tower(f, PLAN), lambda f: tower.build_tower_openings(f, PLAN)),
]


class TestTheWindowsFromWithin:
    @pytest.mark.parametrize('label, whole, openings', PARTS, ids=[p[0] for p in PARTS])
    def test_the_openings_are_part_of_what_the_whole_wall_draws_and_hold_all_its_pictured_glass(self, hero_lib, label, whole, openings):
        full = triangles(build_model(hero_lib, 'whole', whole, levels=(0,), cell=2.5))
        part = triangles(build_model(hero_lib, 'openings', openings, levels=(0,), cell=2.5))
        assert part and part <= full
        assert len(part) < 0.5 * len(full)

        def pictured(found):
            return {t for t in found if t[0].startswith('glass_') and t[0] != 'glass_leaded'}

        # the belfry and the slits of the tower give no light into the church
        if label != 'tower':
            assert pictured(full) == pictured(part)
        assert pictured(part)


def one_triangle(material, corners):
    primitive = Primitive({'POSITION': np.array(corners, dtype='f4'),
                           'NORMAL': np.tile(np.array((0.0, 0.0, 1.0), dtype='f4'), (3, 1)),
                           'TEXCOORD_0': np.zeros((3, 2), dtype='f4'),
                           'TANGENT': np.tile(np.array((1.0, 0.0, 0.0, 1.0), dtype='f4'), (3, 1)),
                           'COLOR_0': np.ones((3, 4), dtype='f4')}, np.array([0, 1, 2], dtype='u4'), material=0, extras={'material': material})
    return Model('t', [Mesh([primitive], 't', [{'name': material}])])


class TestWhatOfAWallReachesIntoTheChurch:
    def reach(self, corners, yaw=0.0, position=(0.0, 0.0, 0.0)):
        return sum(len(p.indices) for p in reaching_in(one_triangle('stone', corners), position, yaw, CathedralPlan()).levels[0].primitives) // 3

    def test_a_triangle_standing_in_an_aisle_is_kept(self):
        assert self.reach([(8.0, 1.0, -20.0), (8.5, 1.0, -20.0), (8.5, 2.0, -20.0)]) == 1

    def test_one_in_the_thickness_of_the_wall_or_outside_it_is_not(self):
        assert self.reach([(9.0, 1.0, -20.0), (9.4, 1.0, -20.0), (9.4, 2.0, -20.0)]) == 0
        assert self.reach([(12.0, 1.0, -20.0), (13.0, 1.0, -20.0), (13.0, 2.0, -20.0)]) == 0

    def test_a_long_triangle_that_crosses_the_church_between_its_corners_is_kept(self):
        assert self.reach([(-12.0, 3.0, -20.0), (12.0, 3.0, -20.0), (12.0, 3.1, -20.0)]) == 1

    @pytest.mark.parametrize('x, y, kept', [(6.1, 15.4, 1), (8.0, 14.9, 0), (0.0, 21.0, 1), (0.0, 25.0, 0)])
    def test_the_spaces_under_the_balconys_roof_and_in_the_vault_are_inside(self, x, y, kept):
        assert self.reach([(x, y, -20.0), (x + 0.05, y, -20.0), (x + 0.05, y + 0.02, -20.0)]) == kept

    def test_the_placement_is_what_puts_it_inside(self):
        outside = [(8.0, 1.0, 20.0), (8.5, 1.0, 20.0), (8.5, 2.0, 20.0)]
        assert self.reach(outside) == 0 and self.reach(outside, yaw=np.pi) == 1

    @pytest.mark.parametrize('sector, low, high', [
        ('beyond', (6.5, 3.0, -45.4), (7.3, 12.0, -45.0)),     # a pier of the apse standing in the end of the south aisle
        ('west', (4.8, 1.0, -7.8), (4.99, 16.0, -7.4)),        # the corner shaft of the south tower in the nave
    ])
    def test_the_apses_pier_and_the_towers_shaft_stay_with_the_windows(self, walkthrough, sector, low, high):
        windows = walkthrough.scene.node_transforms[walkthrough.index['sight-windows-%s' % sector]]
        points = np.concatenate([np.asarray(shape.geometry.positions) for shape in shapes_under(windows)])
        assert np.all((points > low) & (points < high), axis=1).any()


def shapes_under(node):
    for child in getattr(node, 'children', ()):
        if hasattr(child, 'geometry'):
            yield child
        else:
            yield from shapes_under(child)


class TestTheFloorsUnderTheNunnerysDoors:
    """A room downstairs does not draw the floor above and the reverse, so no floor may have a hole to see it through."""

    @pytest.mark.parametrize('level, shell', [(GROUND, nunnery_inside.build_ground_shell), (UPPER, nunnery_inside.build_upper_shell)])
    def test_every_doorway_of_a_partition_has_a_floor(self, hero_lib, level, shell):
        plan = NunneryPlan()
        model = build_model(hero_lib, 'shell', lambda f: shell(f, plan), levels=(0,))
        height = nunnery_inside.GROUND_FLOOR if level == GROUND else plan.floor_up
        floors = []
        for p in model.levels[0].primitives:
            corners = np.asarray(p.positions, dtype='f8')[np.asarray(p.indices).reshape(-1, 3)]
            level_with = np.all(np.abs(corners[:, :, 1] - height) < 0.02, axis=1)
            floors.append(corners[level_with][:, :, [0, 2]])
        floors = np.concatenate(floors)

        def covered(x, z):
            a, b, c = floors[:, 0], floors[:, 1], floors[:, 2]
            point = np.array((x, z))
            sides = [(v[:, 0] - u[:, 0]) * (point[1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (point[0] - u[:, 0]) for u, v in ((a, b), (b, c), (c, a))]
            return bool(np.any(np.all([s >= -1e-9 for s in sides], axis=0) | np.all([s <= 1e-9 for s in sides], axis=0)))

        doors = 0
        for wall in plan.walls(level):
            if wall.level != level:
                continue
            for o in plan.openings_in(wall.name, level):
                if o.kind != 'door':
                    continue
                doors += 1
                for across in (-0.45, 0.0, 0.45):
                    at = wall.pos + across * wall.thickness
                    x, z = (o.centre + 0.013, at) if wall.axis == 'x' else (at, o.centre + 0.013)
                    assert covered(x, z), (o.name, across)
        assert doors


class TestMergingModels:
    def triangle(self, material):
        return one_triangle(material, [(1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 1.0, 0.0)])

    def test_placements_become_one_primitive_for_each_material(self):
        stone, glass = self.triangle('stone'), self.triangle('glass')
        merged = merged_model('both', [(stone, (0.0, 0.0, 0.0), 0.0), (stone, (0.0, 0.0, 10.0), np.pi), (glass, (0.0, 3.0, 0.0), 0.0)])
        by_material = {p.extras['material']: p for p in merged.levels[0].primitives}
        assert set(by_material) == {'stone', 'glass'} and len(merged.levels) == 1
        stone_points = np.asarray(by_material['stone'].positions)
        assert stone_points[3] == pytest.approx((-1.0, 0.0, 10.0), abs=1e-5)
        assert list(np.asarray(by_material['stone'].indices)) == [0, 1, 2, 3, 4, 5]
        assert np.asarray(by_material['stone'].attributes['NORMAL'])[3] == pytest.approx((0.0, 0.0, -1.0), abs=1e-5)
        assert np.asarray(by_material['stone'].attributes['TANGENT'])[3] == pytest.approx((-1.0, 0.0, 0.0, 1.0), abs=1e-5)
        assert np.asarray(by_material['glass'].positions)[0] == pytest.approx((1.0, 3.0, 0.0))

    def test_the_level_asked_for_is_the_one_merged(self):
        model = self.triangle('stone')
        model.levels.append(Mesh([], 't', []))
        assert merged_model('far', [(model, (0.0, 0.0, 0.0), 0.0)], level=-1).levels[0].primitives == []

    def test_every_primitive_can_be_given_one_material(self):
        merged = merged_model('one', [(self.triangle('stone'), (0.0, 0.0, 0.0), 0.0), (self.triangle('glass'), (0.0, 0.0, 0.0), 0.0)], material='lead')
        assert [p.extras['material'] for p in merged.levels[0].primitives] == ['lead']


class TestTheNunnerysFloors:
    """Cameras in the range's rooms, in the close's frame: the range's centre is at x 32, z -29."""

    def at(self, x, y, z):
        ox, oz = SitePlan().range.centre
        return (ox + x, y, oz + z)

    def floors(self, walkthrough, point):
        drawn = walkthrough.drawn(point)
        return ('nunnery-ground-shell' in drawn, 'nunnery-upper-shell' in drawn)

    @pytest.mark.parametrize('x, z', [(-2.6, 5.9), (-2.6, -12.2), (-3.1, -4.3), (1.0, 9.0), (-0.5, 13.4)])
    def test_a_room_downstairs_draws_the_ground_floor_alone(self, walkthrough, x, z):
        assert self.floors(walkthrough, self.at(x, 1.65, z)) == (True, False)

    @pytest.mark.parametrize('x, z', [(0.0, -12.0), (-1.3, 0.0), (0.0, -16.0), (0.0, 5.0), (2.4, 10.5)])
    def test_a_room_upstairs_draws_the_upper_floor_alone(self, walkthrough, x, z):
        assert self.floors(walkthrough, self.at(x, 5.3, z)) == (False, True)

    @pytest.mark.parametrize('point', [(1.0, 1.65, 17.0), (1.0, 5.3, 16.0), (-3.0, 1.65, 13.4), (-2.4, 1.65, 14.25), (0.0, 5.3, 11.0), (-2.5, 5.3, 10.4), (0.0, 5.3, 7.0)])
    def test_where_the_stairwell_is_in_sight_both_floors_are_drawn(self, walkthrough, point):
        assert self.floors(walkthrough, self.at(*point)) == (True, True)

    def test_beside_the_range_both_floors_are_drawn(self, walkthrough):
        assert self.floors(walkthrough, self.at(-8.0, 1.7, 0.0)) == (True, True)


def surfaces(node, parent=None):
    """The triangles that ``node`` and its shown children draw, as an ``(n, 3, 3)`` array in the frame of ``parent``."""
    if not node.visible:
        return np.zeros((0, 3, 3))
    here = _matrix(node) if parent is None else parent @ _matrix(node)
    found = [np.zeros((0, 3, 3))]
    if node.mesh is not None:
        for mesh in node.mesh if isinstance(node.mesh, (list, tuple)) else [node.mesh]:
            points = np.asarray(mesh.positions, dtype='f8') @ here[:3, :3].T + here[:3, 3]
            corners = points[np.asarray(mesh.indices).reshape(-1, 3)]
            found.append(corners[:, ::-1] if np.linalg.det(here[:3, :3]) < 0 else corners)
    found += [surfaces(child, here) for child in node.children]
    return np.concatenate(found)


def first_hit(triangles_, eye, through):
    """Where a ray from ``eye`` through the point ``through`` first meets the face of one of the triangles, or None."""
    eye = np.asarray(eye, dtype='f8')
    along = np.asarray(through, dtype='f8') - eye
    along /= np.linalg.norm(along)
    e1, e2 = triangles_[:, 1] - triangles_[:, 0], triangles_[:, 2] - triangles_[:, 0]
    p = np.cross(along, e2)
    det = (e1 * p).sum(axis=1)
    facing = det > 1e-12
    e1, e2, p, det, start = e1[facing], e2[facing], p[facing], det[facing], eye - triangles_[facing, 0]
    u = (start * p).sum(axis=1) / det
    q = np.cross(start, e1)
    v = q @ along / det
    distance = (e2 * q).sum(axis=1) / det
    met = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6) & (distance > 0.05)
    return eye + along * distance[met].min() if met.any() else None


@pytest.fixture(scope='module')
def elvish(hero_lib):
    """The root node of the elvish cathedral."""
    return build_cathedral(hero_lib, style='elvish').root


def surfaces_named(root, names):
    """The triangles drawn under each shown node of ``root`` called one of ``names``, by that name."""
    found = {}

    def walk(node, parent):
        if not node.visible:
            return
        if node.name in names:
            found[node.name] = surfaces(node, parent)
            return
        for child in node.children:
            walk(child, _matrix(node) if parent is None else parent @ _matrix(node))

    walk(root, None)
    return found


@pytest.fixture(scope='module')
def enclosure(elvish):
    """What a camera inside the elvish church draws of the building while its doors are shut."""
    names = ('church-interior', 'great-door-closed', 'cloister-door-closed', 'sight-windows-beyond', 'sight-windows-west', 'sight-windows-cloister')
    return np.concatenate(list(surfaces_named(elvish, names).values()))


def corner_sets(triangles_):
    """Each triangle as its corners, to the millimetre and in any order."""
    return {tuple(sorted(map(tuple, t))) for t in np.round(triangles_, 3).tolist()}


def find(node, name):
    """The node called ``name`` at or under ``node``, or None."""
    if node.name == name:
        return node
    return next((found for found in (find(child, name) for child in node.children) if found is not None), None)


class TestTheShadowOfTheOutside:
    @pytest.mark.parametrize('sector', SECTORS)
    def test_it_is_cast_by_the_windows_as_they_are_drawn(self, elvish, sector):
        """A window's reveal and tracery keep the sun off the glass, which their coarser forms do not."""
        found = surfaces_named(elvish, ('sight-windows-%s' % sector, 'sight-shadow-%s' % sector))
        drawn = corner_sets(found['sight-windows-%s' % sector])
        assert drawn and drawn <= corner_sets(found['sight-shadow-%s' % sector])

    def test_a_buttress_casts_at_its_middle_level(self, elvish):
        """At the end of an aisle the buttress alone keeps the sun out of the corner, and its coarsest shape lets some by."""
        buttress = find(elvish, 'buttress-south-8')
        middle = SceneNode(mesh=buttress.lod[0].mesh, translation=buttress.translation, rotation=buttress.rotation)
        assert corner_sets(surfaces(middle)) <= corner_sets(surfaces(find(elvish, 'sight-shadow-beyond')))


class TestTheShutChurchHasNoGaps:
    """With the outside undrawn a gap in the church shows the sky."""

    @pytest.mark.parametrize('eye, through', [
        ((0.0, 1.7, -1.75), (-2.7, 1.356, -0.926)),      # beside the wicket
        ((0.0, 1.7, -1.75), (-2.7, 0.186, -0.93)),       # at its foot
        ((0.0, 1.7, -1.75), (-3.96, 3.106, -0.085)),     # over it
    ])
    def test_the_wicket_fills_its_opening(self, enclosure, eye, through):
        assert first_hit(enclosure, eye, through)[2] <= PLAN.portal.leaf_z + 0.01

    @pytest.mark.parametrize('through', [(5.002, 2.962, -49.14), (-5.002, 2.962, -49.14), (3.496, 3.02, -50.756)])
    def test_the_apses_windows_have_sills(self, enclosure, through):
        assert first_hit(enclosure, (0.0, 15.0, -25.0), through)[1] >= PLAN.apse_window(0).sill - 0.01

    @pytest.mark.parametrize('side', [-1.0, 1.0])
    def test_the_roof_over_each_stair_is_walled_off_from_the_balcony(self, enclosure, side):
        hit = first_hit(enclosure, (side * 7.2, 7.6, -40.0), (side * 7.541, 15.867, -7.6))
        assert hit[2] <= PLAN.pier_z(PLAN.stair_bays) + 0.01

    @pytest.mark.parametrize('eye, through', [
        ((8.9, 1.7, -31.9), (5.257, 1.815, -49.354)),
        ((-8.9, 1.7, -31.9), (-5.257, 1.815, -49.354)),
        ((-7.2, 7.6, -40.0), (-5.909, 6.706, -46.395)),
        ((7.2, 7.9, -45.7), (5.946, 14.549, -45.893)),
    ])
    def test_the_east_end_of_each_aisle_is_closed_up_to_the_apse(self, enclosure, eye, through):
        assert first_hit(enclosure, eye, through)[2] >= PLAN.aisle_end - 0.01

    @pytest.mark.parametrize('eye, through', [
        ((7.2, 7.9, -45.7), (5.949, 14.51, -45.884)),     # behind the last pier, from the balcony
        ((-7.2, 7.6, -40.0), (-5.996, 13.916, -45.845)),
        ((7.4, 1.7, -4.0), (4.525, 22.137, 0.0)),         # behind the first pier, from under the stair
    ])
    def test_the_arcades_wall_has_a_face_toward_the_aisle_at_each_end(self, enclosure, eye, through):
        hit = first_hit(enclosure, eye, through)
        assert hit is not None and abs(hit[0]) >= PLAN.arcade_x - 0.05


@pytest.fixture(scope='module')
def apse(hero_lib):
    """The triangles of the apse's outside."""
    model = build_model(hero_lib, 'apse', lambda f: apse_exterior.build_apse_exterior(f, PLAN), levels=(0,))
    return np.concatenate([np.asarray(p.positions, dtype='f8')[np.asarray(p.indices).reshape(-1, 3)] for p in model.levels[0].primitives])


class TestTheEastGable:
    @pytest.mark.parametrize('through', [(0.618, 18.987, -45.4), (3.169, 18.667, -45.4), (-0.868, 17.801, -45.4), (-4.26, 18.43, -45.4)])
    def test_it_does_not_cross_the_inside_of_the_apse(self, apse, through):
        hit = first_hit(apse, (4.0 if through[0] > 0 else -4.0, 1.7, -48.0), through)
        assert hit is None or hit[2] < PLAN.arcade_end - 0.05

    def test_it_stands_above_the_apses_roof(self, apse):
        hit = first_hit(apse, (0.0, 28.5, -60.0), (0.0, 28.5, -45.4))
        assert hit is not None and hit[2] == pytest.approx(PLAN.arcade_end, abs=0.2)


class TestTheSidesOfTheRaisedFloor:
    def test_they_stand_clear_of_the_faces_of_the_arcade(self, hero_lib):
        model = build_model(hero_lib, 'floor', lambda f: inside_floor.build_floor(f, PLAN), levels=(0,), cell=8.0)
        sides = []
        for p in model.levels[0].primitives:
            corners = np.asarray(p.positions, dtype='f8')[np.asarray(p.indices).reshape(-1, 3)]
            sides.append(corners[np.all(np.abs(np.abs(corners[:, :, 0]) - PLAN.arcade_x) < 0.02, axis=1)])
        out = np.abs(np.concatenate(sides)[:, :, 0])
        assert len(out) and out.min() > PLAN.arcade_x + 0.002
