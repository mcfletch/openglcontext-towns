"""The two styles of the cathedral: gothic and elvish are data read by one set of builders."""
import json
import math
import re
import struct

import numpy as np
import pytest
from OpenGLContext.loaders.gltf.writer import write_glb

from openglcontext_towns.heroes.artwork_lace import LACE_PAINTERS, carved_lattice, leaf_net
from openglcontext_towns.heroes.cathedral import (
    apse_exterior,
    buttress,
    church_doors,
    exterior_bay,
    inside_apse,
    inside_bay,
    inside_floor,
    inside_west,
    lace,
    stair,
    tower,
    west_front,
)
from openglcontext_towns.heroes.cathedral.build import build_cathedral
from openglcontext_towns.heroes.cathedral.glazing import hole_quads
from openglcontext_towns.heroes.cathedral.layout import (
    LIGHT_BUDGET,
    church_lamps,
    church_layout,
    window_markers,
)
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.style import ELVISH, GOTHIC, STYLES, style_named
from openglcontext_towns.heroes.cathedral.walls import outline_area, wall_frame
from openglcontext_towns.heroes.model import build_model


class TestTheStyles:
    def test_there_are_two_and_the_plan_is_gothic_until_told_otherwise(self):
        assert set(STYLES) == {'gothic', 'elvish'}
        assert CathedralPlan().style == 'gothic' and CathedralPlan().look is GOTHIC
        assert CathedralPlan(style='elvish').look is ELVISH

    def test_an_unknown_style_names_the_ones_there_are(self):
        with pytest.raises(KeyError, match='elvish'):
            style_named('baroque')

    def test_the_elvish_arch_is_sharper_and_its_piers_more_slender(self):
        assert ELVISH.sharp < GOTHIC.sharp
        assert ELVISH.shafts > GOTHIC.shafts and ELVISH.shaft_radius < GOTHIC.shaft_radius
        assert ELVISH.flyer_half < GOTHIC.flyer_half and ELVISH.spire_height > GOTHIC.spire_height

    def test_only_the_elvish_church_has_lace_a_lattice_of_ribs_and_dapples(self):
        assert (GOTHIC.lace, GOTHIC.lattice_ribs, GOTHIC.dapples) == (False, False, False)
        assert (ELVISH.lace, ELVISH.lattice_ribs, ELVISH.dapples) == (True, True, True)
        assert ELVISH.indoor_sky > GOTHIC.indoor_sky


class TestOnePlanTwoManners:
    def test_the_dimensions_are_shared(self):
        g, e = CathedralPlan(), CathedralPlan(style='elvish')
        for name in ('length', 'crown', 'buttress_x', 'balcony_seats'):
            value = getattr(g, name)
            assert (value() if callable(value) else value) == (getattr(e, name)() if callable(getattr(e, name)) else getattr(e, name))

    def test_the_elvish_arcade_arch_has_the_same_springing_and_rise_but_a_sharper_head(self):
        g, e = CathedralPlan(), CathedralPlan(style='elvish')
        assert (e.lower_arch.spring, e.lower_arch.rise, e.lower_arch.span) == (g.lower_arch.spring, g.lower_arch.rise, g.lower_arch.span)
        assert e.lower_arch.height(1.0) < g.lower_arch.height(1.0)

    def test_the_vault_and_the_clerestory_window_follow_the_style(self):
        g, e = CathedralPlan(), CathedralPlan(style='elvish')
        assert e.vault.sharp == ELVISH.sharp and g.vault.sharp == GOTHIC.sharp
        assert e.clerestory_window().arch.sharp == ELVISH.sharp
        assert e.crown == g.crown

    def test_a_window_takes_the_fine_picture_of_the_style(self):
        e = CathedralPlan(style='elvish')
        assert e.clerestory_window().glass == 'glass_clerestory_fine' and e.rose.glass == 'glass_rose_goddess_fine'
        assert CathedralPlan().clerestory_window().glass == 'glass_clerestory'
        assert e.apse_glass()[4] == 'glass_goddess_fine' and len(set(e.apse_glass())) == 5

    def test_the_markers_name_the_subject_of_a_fine_window_too(self):
        markers = window_markers(CathedralPlan(style='elvish'))
        centre = next(m for m in markers if m.name == 'window-apse-4')
        assert dict(centre.extras)['subject'] == 'the Silver Huntress'

    def test_the_elvish_clerestory_still_clears_the_vault_ribs(self):
        e = CathedralPlan(style='elvish')
        window = e.clerestory_window()
        for s, t in window.arch.points(20):
            assert t < e.vault.wall.height(s) - 0.2


class TestTheLace:
    def test_the_net_is_mostly_open_and_repeats(self):
        stone = leaf_net(256, 4, 4, 0.05)
        assert 0.25 < stone.mean() < 0.75
        assert np.allclose(leaf_net(256, 4, 4, 0.05)[:, :64], stone[:, :64])

    def test_the_cutout_picture_has_openings_and_bars(self):
        picture = LACE_PAINTERS['lace_net'](128)
        assert picture.alpha is not None and 0.05 < picture.alpha.mean() < 0.95

    def test_the_dapple_is_blended_and_glows(self):
        picture = LACE_PAINTERS['lace_dapple'](64)
        assert picture.alpha is not None and picture.emissive is not None and float(picture.alpha.max()) <= 0.6

    def test_the_carved_wall_is_pale_stone_with_its_pattern_in_relief(self):
        picture = LACE_PAINTERS['lace_stone'](256)
        assert picture.alpha is None and float(picture.colour.mean()) > 0.7
        assert float(np.ptp(picture.height)) > 0.5
        raised = carved_lattice(256)
        assert 0.1 < float(raised.mean()) < 0.45

    def test_an_overlay_covers_exactly_the_outline(self, hero_lib):
        e = CathedralPlan(style='elvish')
        outline = e.clerestory_window().outline(14)
        wall = wall_frame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        model = build_model(hero_lib, 'overlay', lambda f: lace.overlay(f, wall, outline, 0.0), levels=(0,), cell=50.0)
        quads = hole_quads(outline)
        assert sum(abs(outline_area(list(q))) for q in quads) == pytest.approx(abs(outline_area(outline)))
        assert model.triangles(0) == 2 * len(quads)


@pytest.fixture(scope='module')
def elvish(hero_lib):
    return build_cathedral(hero_lib, style='elvish')


@pytest.fixture(scope='module')
def gothic(hero_lib):
    return build_cathedral(hero_lib, style='gothic')


def names(site):
    data = write_glb([site.root])
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length])


class TestTheElvishChurchBuilt:
    def test_it_is_the_default_and_nothing_is_missing(self, hero_lib, elvish):
        assert build_cathedral(hero_lib).church.models['exterior-bay'].triangles(0) == elvish.church.models['exterior-bay'].triangles(0)
        assert elvish.missing == []

    def test_the_documents_have_the_same_nodes_and_doors_in_both_styles(self, elvish, gothic):
        # the elvish church has dapples of light on its floor and a stag beside the goddess; a node named for its piece takes the elvish statue's name
        a = {str(n.get('name')).replace('elf_statue_goddess_small', 'statue_goddess_small') for n in names(elvish)['nodes'] if not str(n.get('name', '')).startswith(('dapple', 'statue-stag'))}
        b = {str(n.get('name')) for n in names(gothic)['nodes']}
        assert a == b

    def test_the_lace_is_in_the_windows_and_the_arcades_and_not_in_the_gothic_church(self, elvish, gothic):
        def used(site, model):
            return {p.extras['material'] for level in site.church.models[model].levels for p in level.primitives}
        assert 'lace_stone' in used(elvish, 'exterior-bay') and 'lace_stone' not in used(gothic, 'exterior-bay')
        # the bars of tracery are most of what an elvish bay is made of
        for name in ('exterior-bay', 'bay-in', 'west-front', 'apse-exterior', 'apse-in'):
            assert elvish.triangles(name) > gothic.triangles(name) + 3000, name

    def test_the_bars_are_gone_from_the_furthest_level(self, elvish, gothic):
        for name in ('exterior-bay', 'west-front', 'apse-exterior'):
            assert elvish.triangles(name, 2) < 2 * gothic.triangles(name, 2) + 400, name

    def test_the_vault_carries_a_lattice_of_ribs_and_the_pier_a_fan_of_shafts(self, elvish, gothic):
        assert elvish.triangles('vault-bay') > 1.5 * gothic.triangles('vault-bay')
        assert elvish.triangles('pier-in') > gothic.triangles('pier-in')

    def test_the_spire_is_a_needle_over_an_open_lantern(self, elvish, gothic):
        assert elvish.church.models['tower-south'].bounds()[1][1] > gothic.church.models['tower-south'].bounds()[1][1] + 8.0

    def test_the_floor_is_dappled_in_the_bays_before_the_choir(self, elvish, gothic):
        document = names(elvish)
        dapples = [n for n in document['nodes'] if re.fullmatch(r'dapple-\d', str(n.get('name', '')))]
        assert len(dapples) == 5 and not any(str(n.get('name', '')).startswith('dapple') for n in names(gothic)['nodes'])
        assert all(n['extras']['OGLC_collides'] is False for n in dapples)

    def test_the_lace_levels_get_simpler(self, elvish):
        for name in ('exterior-bay', 'west-front', 'tower-south', 'apse-exterior'):
            counts = [elvish.triangles(name, k) for k in range(3)]
            assert counts[0] > counts[1] > counts[2] > 0, (name, counts)

    def test_the_lights_stay_within_the_budget_and_the_nave_is_brighter(self, elvish):
        document = names(elvish)
        zone = next(n for n in document['nodes'] if n.get('name') == 'church-inside')['extensions']['OGLC_zone']
        assert len(zone['extensions']['KHR_lights_punctual']['nodes']) <= LIGHT_BUDGET
        assert zone['environment']['intensity'] == ELVISH.indoor_sky


class TestTheElvishDoorsAndCrests:
    def _leaf(self, hero_lib, plan, **options):
        return build_model(hero_lib, 'leaf', lambda f: church_doors.build_great_leaf(f, plan, **options), levels=(0,), cell=50.0)

    def _of(self, model, material):
        return [np.asarray(p.positions) for p in model.levels[0].primitives if p.extras['material'] == material]

    def test_the_elvish_leaf_carries_a_tree_of_silver_in_place_of_the_straps(self, hero_lib):
        elf, human = (self._leaf(hero_lib, CathedralPlan(style=s), side=1.0) for s in ('elvish', 'gothic'))
        assert not self._of(elf, 'door_silver') and self._of(human, 'door_silver')
        assert sum(len(p) for p in self._of(elf, 'silver')) > 2000
        assert np.allclose(elf.bounds()[0][1], human.bounds()[0][1], atol=0.05) and elf.bounds()[1][1] == pytest.approx(human.bounds()[1][1], abs=0.05)

    def test_no_silver_hangs_in_the_wicket_s_opening(self, hero_lib):
        plan = CathedralPlan(style='elvish')
        leaf = self._leaf(hero_lib, plan, side=-1.0, wicket=True)
        (u0, _), (u1, _), (_, top), _ = church_doors.wicket_hole(plan)
        silver = np.concatenate(self._of(leaf, 'silver'))
        inside = (silver[:, 0] > u0 + 0.08) & (silver[:, 0] < u1 - 0.08) & (silver[:, 1] < top - 0.08)
        assert not inside.any()

    def test_the_elvish_roof_line_is_crested_with_lace(self, elvish, gothic):
        crown = CathedralPlan(style='elvish').cornice
        def above(site):
            return max(float(np.asarray(p.positions)[:, 1].max()) for p in site.church.models['exterior-bay'].levels[0].primitives if p.extras['material'] == 'marble_carved')
        assert above(elvish) > crown + 0.7 > above(gothic)


class TestTheElvishLight:
    def test_the_lamps_are_cooler_paler_and_softer_than_the_gothic_ones(self):
        gothic, elf = (church_lamps(CathedralPlan(style=s)) for s in ('gothic', 'elvish'))
        assert [lamp.name for lamp in gothic] == [lamp.name for lamp in elf]
        chandelier = next(lamp for lamp in elf if lamp.name.startswith('chandelier'))
        assert chandelier.colour[2] >= chandelier.colour[0]
        for a, b in zip(gothic, elf):
            assert b.intensity < a.intensity and min(b.colour) >= min(a.colour)


class TestTheElvishFittings:
    def test_the_communion_rail_is_a_screen_of_tracery_in_the_same_places(self):
        g, e = (church_layout(CathedralPlan(style=s)) for s in ('gothic', 'elvish'))
        gothic = [(p.x, p.z) for p in g if p.name == 'cath_rail']
        assert gothic == [(p.x, p.z) for p in e if p.name == 'elf_rail']
        assert len(gothic) == 4 and not any(p.name == 'cath_rail' for p in e)

    def test_the_tympanum_over_the_elvish_door_is_silver_lace_on_blue(self, hero_lib):
        def used(style):
            model = build_model(hero_lib, 'front', lambda f: west_front.build_west_front(f, CathedralPlan(style=style)), levels=(0,), cell=50.0)
            return {p.extras['material'] for p in model.levels[0].primitives}
        assert 'relief_goddess' not in used('elvish') and {'silver', 'vault_plaster'} <= used('elvish')
        assert 'relief_goddess' in used('gothic') and 'silver' not in used('gothic')

    def test_the_elvish_balcony_s_rails_are_slimmer(self, hero_lib):
        def reach(style):
            plan = CathedralPlan(style=style)
            model = build_model(hero_lib, 'balcony', lambda f: inside_bay._balcony(f, plan, inside_bay.nave_face(plan), False), levels=(0,), cell=50.0)
            return float(model.bounds()[0][0])
        assert reach('elvish') > reach('gothic') + 0.1

    def test_the_apse_lamps_stand_back_from_the_elvish_glass(self):
        for look in (GOTHIC, ELVISH):
            plan = CathedralPlan(style=look.name)
            cx, cz = plan.apse_centre
            for lamp in church_lamps(plan):
                if lamp.name.startswith('glass-'):
                    assert plan.apse_radius - math.hypot(lamp.x - cx, lamp.z - cz) == pytest.approx(look.glass_standoff)
        assert ELVISH.glass_standoff > 2.0 * GOTHIC.glass_standoff

    def test_the_elvish_apse_lamps_are_turned_down_further_than_the_rest(self):
        gothic, elf = ({lamp.name: lamp.intensity for lamp in church_lamps(CathedralPlan(style=s))} for s in ('gothic', 'elvish'))
        # pale glass and white tracery wash out under the power the coloured glass takes
        assert elf['glass-goddess'] / gothic['glass-goddess'] < 0.7 * elf['chandelier-1'] / gothic['chandelier-1']

    def test_the_portal_s_glow_is_cool_and_faint_in_the_elvish_church(self, elvish, gothic):
        def portal(site):
            document = names(site)
            return [light for light in document['extensions']['KHR_lights_punctual']['lights'] if str(light.get('name', '')).startswith('portal-')]
        a, b = portal(elvish), portal(gothic)
        assert len(a) == len(b) == 2
        assert a[0]['intensity'] < 0.2 * b[0]['intensity'] and a[0]['color'][2] > a[0]['color'][0]

    def test_the_gallery_s_screen_hangs_above_the_eyes_of_the_balcony(self, hero_lib):
        plan = CathedralPlan(style='elvish')
        model = build_model(hero_lib, 'screens', lambda f: inside_bay._bay_lace(f, plan, inside_bay.nave_face(plan), False), levels=(0,), cell=50.0)
        points = np.concatenate([np.asarray(p.positions) for p in model.levels[0].primitives])
        standing = (np.abs(points[:, 2]) < 1.0) & (points[:, 1] > plan.balcony + 0.1) & (points[:, 1] < plan.balcony + 1.7)
        assert not standing.any()
        # and the screen is there, above
        assert ((np.abs(points[:, 2]) < 1.0) & (points[:, 1] > plan.balcony + 1.7) & (points[:, 1] < plan.upper_arch.crown)).any()


class TestTheElvishLantern:
    def test_its_faces_are_tracery_of_stone_close_to_and_a_cut_out_net_far_off(self, hero_lib):
        plan = CathedralPlan(style='elvish')
        model = build_model(hero_lib, 'lantern', lambda f: tower._lantern(f, plan, 0.0, 0.0, 2.0, 0.0, tower.LANTERN), levels=(0, 2), cell=50.0)
        near, far = ({p.extras['material'] for p in level.primitives} for level in model.levels)
        assert 'lace_net' not in near and 'lace_net' in far
        points = np.concatenate([np.asarray(p.positions) for p in model.levels[0].primitives])
        assert np.hypot(points[:, 0], points[:, 2]).max() < 2.25
        assert 10000 < model.triangles(0) < 50000 and model.triangles(1) < model.triangles(0) / 4


def covered(model, axis, value, point, facing):
    """Whether a face of the finest level in the plane where coordinate ``axis`` is ``value`` covers ``point`` (the other two coordinates in
    order) and looks toward ``facing`` (+1 or -1) along that axis."""
    others = [k for k in range(3) if k != axis]
    u, v = point
    for primitive in model.levels[0].primitives:
        positions = np.asarray(primitive.positions, dtype='f8')
        corners = positions[np.asarray(primitive.indices).reshape(-1, 3)]
        corners = corners[np.all(np.abs(corners[:, :, axis] - value) < 0.01, axis=1)]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        corners = corners[normals[:, axis] * facing > 0]
        if not len(corners):
            continue
        a, b, c = (corners[:, k][:, others] for k in range(3))
        sides = [(q[:, 0] - p[:, 0]) * (v - p[:, 1]) - (q[:, 1] - p[:, 1]) * (u - p[:, 0]) for p, q in ((a, b), (b, c), (c, a))]
        if np.any(np.all(np.stack(sides) >= -1e-9, axis=0) | np.all(np.stack(sides) <= 1e-9, axis=0)):
            return True
    return False


def shell(hero_lib, builder):
    return build_model(hero_lib, 'shell', builder, levels=(0,), cell=50.0)


@pytest.mark.parametrize('style', ['gothic', 'elvish'])
class TestNoSkyShowsFromInside:
    def test_the_east_end_is_closed_up_to_the_sloping_ceiling(self, hero_lib, style):
        plan = CathedralPlan(style=style)
        model = shell(hero_lib, lambda f: inside_apse.build_east_in(f, plan))
        low, high = inside_bay.roof_underside(plan)
        assert covered(model, 2, plan.aisle_end, (plan.arcade_x + 0.3, low + (high - low) * 0.5), +1)

    def test_the_outer_wall_reaches_the_east_end(self, hero_lib, style):
        plan = CathedralPlan(style=style)
        model = shell(hero_lib, lambda f: inside_apse.build_east_in(f, plan))
        z = (plan.aisle_end + plan.pier_z(plan.bays)) / 2.0
        low, _high = inside_bay.roof_underside(plan)
        for y in (0.2, 3.0, plan.balcony + 2.0, low - 0.2):
            assert covered(model, 0, plan.aisle_x, (y, z), -1), y

    def test_the_outer_wall_and_ceiling_reach_the_west_wall(self, hero_lib, style):
        plan = CathedralPlan(style=style)
        model = shell(hero_lib, lambda f: inside_west.build_end_strip(f, plan))
        z = (-plan.west_wall + plan.pier_z(0)) / 2.0
        for y in (0.2, 4.5, plan.stair_ceiling - 0.2):
            assert covered(model, 0, plan.aisle_x, (y, z), -1), y
        assert covered(model, 1, plan.stair_ceiling, ((plan.arcade_x + plan.aisle_x) / 2.0, z), -1)

    def test_the_raised_floor_of_the_choir_has_sides_toward_the_aisles(self, hero_lib, style):
        plan = CathedralPlan(style=style)
        model = shell(hero_lib, lambda f: inside_floor.build_floor(f, plan))
        steps = plan.steps()
        spans = [(step, steps[k + 1].z if k + 1 < len(steps) else plan.apse_centre[1]) for k, step in enumerate(steps)]
        for step, east in spans:
            z = (step.z + east) / 2.0
            for sign in (-1.0, 1.0):
                assert covered(model, 0, sign * plan.arcade_x, (step.top / 2.0, z), sign), (z, sign)

    def test_the_space_over_the_stair_s_ceiling_is_closed_toward_the_balcony(self, hero_lib, style):
        plan = CathedralPlan(style=style)
        model = shell(hero_lib, lambda f: stair.build_stair(f, plan))
        low, high = inside_bay.roof_underside(plan)
        for x, y in ((plan.arcade_x + 0.3, plan.stair_ceiling + 0.5), (plan.aisle_x - 0.3, low - 0.3), (plan.arcade_x + 0.2, high - 0.4)):
            assert covered(model, 2, plan.pier_z(plan.stair_bays), (x, y), -1), (x, y)

    def test_the_clerestory_window_under_the_tower_is_glazed(self, hero_lib, style):
        plan = CathedralPlan(style=style)
        model = shell(hero_lib, lambda f: exterior_bay.build_bay_side(f, plan, tower=True))
        window = plan.clerestory_window()
        assert covered(model, 0, plan.clerestory_x - plan.pier / 2.0, (window.sill + 1.0, -window.centre + 0.3), -1)


class TestTheElvishPinnacles:
    def _spike(self, hero_lib, style, builder):
        plan = CathedralPlan(style=style)
        return plan, np.concatenate([np.asarray(p.positions) for p in shell(hero_lib, lambda f: builder(f, plan)).levels[0].primitives])

    def test_a_buttress_ends_in_a_thin_spike_with_leaves(self, hero_lib):
        tips, waists = {}, {}
        for style in ('gothic', 'elvish'):
            plan, points = self._spike(hero_lib, style, buttress.build_buttress)
            above = points[(np.abs(points[:, 0] - (plan.buttress_x - 0.85)) < 0.6) & (points[:, 1] > buttress.PIER_TOP + 0.15)]
            tips[style] = above[:, 1].max()
            waists[style] = float(np.abs(above[above[:, 1] < buttress.PIER_TOP + 1.5][:, 2]).max())
        assert tips['elvish'] > tips['gothic'] + 0.3
        assert waists['elvish'] < 0.15 < waists['gothic']

    def test_the_apse_s_piers_carry_the_same_spikes(self, hero_lib):
        tops = {style: self._spike(hero_lib, style, lambda f, plan: apse_exterior._piers(f, plan))[1][:, 1].max() for style in ('gothic', 'elvish')}
        assert tops['elvish'] > tops['gothic'] + 0.3
