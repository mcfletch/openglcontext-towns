"""Which areas of the Wyvern's Nest a camera is drawn, by where it stands."""
import math

import pytest
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.writer import write_glb
from OpenGLContext.passes import zonelayers
from OpenGLContext.physics.zones import scene_zones

from openglcontext_towns.heroes.masonry import polar
from openglcontext_towns.heroes.tavern import upstairs
from openglcontext_towns.heroes.tavern.areas import AREAS, UPPER_ROOMS
from openglcontext_towns.heroes.tavern.build import build_tavern
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.heroes.tavern.rooms import room_span

PLAN = TavernPlan()
DOORS = ('family-door', 'family-postern', 'dormitory-door', 'dormitory-postern')
ANNEX = {'annex', 'annex-north', 'annex-south'}
UPPER = set(UPPER_ROOMS)


@pytest.fixture(scope='module')
def drawn(hero_lib):
    """A function from a camera's position to the areas of the interior it is drawn there, with every door open."""
    tavern = build_tavern(hero_lib, ground=False, door_open=True, secret_open=DOORS)
    scene = loader.load_gltf(write_glb([tavern.root]), base_url='http://example/tavern.glb')
    zones = scene_zones(scene.sceneGraph)
    table = zonelayers.ZoneTable(zones)

    def at(place):
        place = tuple(float(v) for v in place)
        hidden = {node.DEF for node in zonelayers.hidden_nodes(zones, lambda: zonelayers.point_weights(table, place))}
        return {area for area in AREAS if 'interior_' + area.replace('-', '_') not in hidden}

    return at


def in_room(name, radius, share=0.5, height=1.65):
    """A point in the upper room ``name``, ``share`` of the way from the partition it starts at to the one it ends at."""
    start, end = room_span(PLAN, UPPER_ROOMS.index(name))
    return polar(radius, start + (end - start) * share, PLAN.upper_floor + height)


class TestFromTheHall:
    @pytest.mark.parametrize('place', [
        (0.0, 1.6, 7.0),                      # the common room, inside the front door
        (-6.0, 1.6, -3.0),                    # among the tables
        (0.0, 2.2, 2.5),                      # by the hearth
        tuple(polar(8.0, math.radians(30.0), 4.5)),     # on the gallery
        tuple(polar(7.0, math.radians(-100.0), 6.5)),   # over the gallery, under the beams
        (0.0, 1.6, 10.5),                     # the front doorway
        (0.0, 1.6, -10.5),                    # the doorway to the yard
    ])
    def test_the_hall_is_drawn_and_no_room_upstairs_nor_private_room(self, drawn, place):
        seen = drawn(place)
        assert {'hall', 'mural-stair'} <= seen
        assert not seen & (UPPER | {'annex-north', 'annex-south'})

    def test_the_passage_to_the_annex_is_drawn_the_annex_and_its_rooms(self, drawn):
        assert {'hall'} | ANNEX <= drawn((10.2, 1.6, 0.0))
        assert not drawn((10.2, 1.6, 0.0)) & UPPER


class TestFromTheAnnex:
    def test_the_corridor_is_drawn_the_hall_and_both_rooms(self, drawn):
        for x in (12.5, 16.0, 21.0):
            seen = drawn((x, 1.6, 0.0))
            assert {'hall'} | ANNEX <= seen, x
            assert not seen & UPPER

    @pytest.mark.parametrize('place', [(14.0, 1.6, 4.0), (17.0, 1.6, 4.4), (13.0, 1.6, 2.0), (20.5, 1.6, 1.2), (19.7, 1.6, 2.45),
                                       (14.45, 1.6, 1.2), (14.0, 1.6, -3.5), (17.0, 1.6, -4.0), (13.0, 1.6, -1.5), (19.5, 1.6, -1.95)])
    def test_a_private_room_is_drawn_the_annex_and_not_the_hall(self, drawn, place):
        assert drawn(place) == ANNEX

    @pytest.mark.parametrize('side', [-1.0, 1.0])
    def test_in_a_private_room_s_doorway_the_hall_is_still_drawn(self, drawn, side):
        assert {'hall'} | ANNEX <= drawn((14.45, 1.6, side * 0.85))


class TestFromUpstairs:
    @pytest.mark.parametrize('room', UPPER_ROOMS)
    @pytest.mark.parametrize('radius', [2.2, 6.0, 9.0, 10.4])
    def test_the_rooms_upstairs_are_drawn_and_nothing_downstairs(self, drawn, room, radius):
        seen = drawn(in_room(room, radius))
        assert UPPER | {'secret', 'mural-stair'} <= seen
        assert not seen & ({'hall'} | ANNEX)

    @pytest.mark.parametrize('height', [0.5, 2.5, upstairs.ceiling_height(PLAN) - PLAN.upper_floor - 0.3])
    def test_at_any_height_a_camera_is_at(self, drawn, height):
        seen = drawn(in_room('guest-east', 5.0, height=height))
        assert seen >= UPPER and 'hall' not in seen


class TestOnTheStairs:
    def test_the_door_of_the_wall_stair_on_the_gallery_looks_down_the_hall(self, drawn):
        seen = drawn(polar(9.7, PLAN.mural_stair[0], PLAN.gallery + 1.65))
        assert {'hall', 'mural-stair'} <= seen

    def test_the_head_of_the_wall_stair_is_drawn_both_floors(self, drawn):
        seen = drawn(polar(10.4, PLAN.mural_stair[1], PLAN.upper_floor + 1.65))
        assert {'hall', 'mural-stair', 'secret'} | UPPER <= seen

    def test_half_way_up_it_the_top_floor_s_nearest_room_is_drawn(self, drawn):
        middle = (PLAN.mural_stair[0] + PLAN.mural_stair[1]) / 2.0
        height = (PLAN.gallery + PLAN.upper_floor) / 2.0 + 1.65
        assert {'hall', 'mural-stair', 'staff'} <= drawn(polar(10.4, middle, height))

    @pytest.mark.parametrize('index', [0.1, 0.4, 0.7, 0.95])
    def test_the_hidden_stair_is_drawn_itself_and_the_room_it_comes_out_in(self, drawn, index):
        line = PLAN.secret_routes[0].walking_line()
        x, y, z = line[int(index * (len(line) - 1))]
        seen = drawn((x, y + 1.5, z))
        assert {'secret', 'family'} <= seen
        assert not seen & ANNEX


class TestFromOutside:
    def test_before_the_open_door_the_hall_is_drawn_and_not_the_rooms_at_the_back(self, drawn):
        seen = drawn((0.0, 1.7, 17.0))
        assert 'hall' in seen
        assert not seen & {'guest-back', 'staff', 'secret'}

    @pytest.mark.parametrize('place', [(0.0, 1.7, 60.0), (30.0, 1.7, 0.0), (-20.0, 1.7, -20.0), (0.0, 30.0, 0.0), (16.0, 1.7, 9.0)])
    def test_away_from_every_opening_nothing_indoors_is_drawn(self, drawn, place):
        assert drawn(place) == set()

    def test_before_the_open_postern_the_stair_behind_it_is_drawn(self, drawn):
        route = PLAN.secret_routes[0]
        seen = drawn(polar(PLAN.r_out + 2.0, route.postern, 1.7))
        assert 'secret' in seen
        assert not seen & (ANNEX | {'guest-back'})


def test_every_area_is_drawn_from_somewhere(drawn):
    places = [(0.0, 1.6, 7.0), (14.0, 1.6, 0.0), in_room('staff', 6.0)]
    assert set().union(*[drawn(p) for p in places]) == set(AREAS)
