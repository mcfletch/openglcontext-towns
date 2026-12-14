"""The close as arithmetic: the church, the range, the walks and the yards stand clear of one another inside the wall."""
import pytest

from openglcontext_towns.heroes.cathedral.site import Rect, SitePlan


@pytest.fixture(scope='module')
def site():
    return SitePlan()


def church_rect(site):
    c = site.church
    return Rect(-c.buttress_x, c.buttress_x, 0.0, -c.length)


class TestTheClose:
    def test_the_range_stands_inside_the_wall_and_clear_of_the_church(self, site):
        assert site.range.within(site.close)
        assert not site.range.overlaps(church_rect(site), gap=10.0)

    def test_the_walk_runs_the_length_of_the_range_on_its_church_side(self, site):
        assert site.walk.x1 == site.range.x0
        assert (site.walk.z0, site.walk.z1) == (site.range.z0, site.range.z1)

    def test_the_cross_walk_leaves_the_church_door_and_meets_the_front_walk(self, site):
        cross = site.cross_walk
        assert cross.x0 == site.church.outer_x and cross.x1 == site.walk.x0
        assert cross.z1 < site.church_door[1] < cross.z0
        assert site.walk.z1 < cross.z1 and cross.z0 < site.walk.z0

    def test_the_garth_and_the_kitchen_garden_share_the_strip_between_church_and_walk_and_do_not_meet_the_cross_walk(self, site):
        garth, garden, cross = site.garth, site.kitchen_garden, site.cross_walk
        assert not garth.overlaps(garden) and not garth.overlaps(cross) and not garden.overlaps(cross)
        assert garth.z1 == pytest.approx(cross.z0) and garden.z0 == pytest.approx(cross.z1)
        assert garth.x1 == site.walk.x0 and garden.x1 == site.walk.x0

    def test_the_garth_is_wide_enough_for_a_fountain_a_tree_and_the_paths_round_them(self, site):
        assert site.garth.width >= 10.0 and site.garth.depth >= 18.0

    def test_the_garden_ground_does_not_touch_the_church_buttresses(self, site):
        assert site.garth.x0 > site.church.buttress_x and site.kitchen_garden.x0 > site.church.buttress_x

    def test_the_poultry_yard_is_behind_the_range_inside_the_wall(self, site):
        assert site.poultry_yard.x0 > site.range.x1
        assert site.poultry_yard.within(site.close)
        assert site.poultry_yard.width >= 10.0

    def test_the_gate_is_in_the_plaza_wall_and_the_path_reaches_the_range_door(self, site):
        gx, gz = site.gate
        assert gz == site.close.z0
        assert site.close.x0 + site.gate_width / 2.0 < gx < site.close.x1
        assert site.range.x0 < site.door_x < site.range.x1
        assert site.forecourt.contains(gx, gz - 1.0) and site.forecourt.contains(site.door_x, site.range.z0 + 0.5)

    def test_the_tree_and_the_fountain_stand_in_the_garth_apart_from_each_other(self, site):
        tx, tz = site.tree
        fx, fz = site.fountain
        assert site.garth.contains(tx, tz, 2.0) and site.garth.contains(fx, fz, 2.0)
        assert ((tx - fx) ** 2 + (tz - fz) ** 2) ** 0.5 > 4.0
        assert not site.cross_walk.contains(tx, tz, -2.0) and not site.cross_walk.contains(fx, fz, -2.0)

    def test_the_wall_leaves_the_south_tower_clear_where_it_leaves_the_plaza(self, site):
        assert site.close.x0 == site.church.outer_x
        assert site.close.z0 < site.church.towers[1].z0
