"""The stair in the thickness of the wall is a closed passage of stone that a walker climbs from the gallery to the upper floor."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import polar
from openglcontext_towns.heroes.tavern import inside
from openglcontext_towns.heroes.tavern.plan import UPPER_SPLAY_WIDTH, TavernPlan, separation
from openglcontext_towns.meshbuilder import MeshBuilder

PLAN = TavernPlan()
START, END = PLAN.mural_stair
HALF = math.asin(0.575 / PLAN.r_in)
MIDDLE = PLAN.r_in + 0.9


@pytest.fixture(scope='module')
def passage(hero_lib):
    """The corners of every triangle of the stair in the wall, shaped (n, 3, 3)."""
    frame = Frame(MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=50.0), (0.0, 0.0, 0.0), 0.0, None)
    inside.build_mural_stair(frame, PLAN)
    return np.concatenate([np.concatenate(c.positions)[np.concatenate(c.indices).reshape(-1, 3)] for c in frame.mesh.chunks.values()])


def first_seen(triangles, start, direction):
    """The distance from ``start`` along ``direction`` to the nearest triangle that faces back toward it, or infinity."""
    a = triangles[:, 0]
    e1, e2 = triangles[:, 1] - a, triangles[:, 2] - a
    p = np.cross(direction, e2)
    det = np.einsum('ij,ij->i', e1, p)
    # a positive determinant is a triangle wound to face the ray; the others are culled
    live = det > 1e-9
    t0 = start - a[live]
    u = np.einsum('ij,ij->i', t0, p[live]) / det[live]
    q = np.cross(t0, e1[live])
    v = q @ direction / det[live]
    t = np.einsum('ij,ij->i', e2[live], q) / det[live]
    hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 1e-6)
    return float(t[hit].min()) if hit.any() else math.inf


def floor_under(triangles, radius, angle, above):
    start = polar(radius, angle, above)
    return above - first_seen(triangles, start, np.array([0.0, -1.0, 0.0]))


def leaves_by_a_door(start, direction):
    """Whether the ray from ``start`` goes out into the tavern through one of the stair's two doorways."""
    across = direction[[0, 2]]
    a = float(across @ across)
    if a < 1e-12:
        return False
    b = float(start[[0, 2]] @ across)
    c = float(start[[0, 2]] @ start[[0, 2]]) - PLAN.r_in ** 2
    if b * b - a * c <= 0.0:
        return False
    point = start + direction * (-b - math.sqrt(b * b - a * c)) / a
    angle = math.atan2(point[0], point[2])
    return any(separation(angle, door) <= HALF + 0.002 and floor - 0.01 <= point[1] <= floor + 2.11
               for door, floor in ((START, PLAN.gallery), (END, PLAN.upper_floor)))


def directions(count):
    """``count`` unit vectors spread evenly over the sphere."""
    k = np.arange(count) + 0.5
    y = 1.0 - 2.0 * k / count
    turn = k * math.pi * (3.0 - math.sqrt(5.0))
    ring = np.sqrt(1.0 - y * y)
    return np.stack([ring * np.cos(turn), y, ring * np.sin(turn)], axis=1)


@pytest.mark.parametrize('along', [0.0, 0.12, 0.3, 0.5, 0.7, 0.88, 1.0])
def test_from_inside_the_passage_only_stone_and_its_two_doorways_are_seen(passage, along):
    angle = START + (END - START) * along
    start = polar(MIDDLE, angle, floor_under(passage, MIDDLE, angle, PLAN.gallery + (PLAN.upper_floor - PLAN.gallery) * along + 1.7) + 1.4)
    through = [tuple(d.round(2)) for d in directions(600) if first_seen(passage, start, d) == math.inf and not leaves_by_a_door(start, d)]
    assert through == []


@pytest.mark.parametrize('door, floor', [(START, PLAN.gallery), (END, PLAN.upper_floor)], ids=['gallery', 'upper floor'])
def test_each_doorway_is_level_with_its_floor_all_the_way_through(passage, door, floor):
    for radius in (PLAN.r_in + 0.05, PLAN.r_in + 0.28, MIDDLE, PLAN.r_in + 1.4):
        for offset in (-0.8 * HALF, 0.0, 0.8 * HALF):
            assert floor_under(passage, radius, door + offset, floor + 1.5) == pytest.approx(floor, abs=0.01)


def test_the_steps_climb_from_one_door_to_the_other_one_rise_at_a_time(passage):
    angles = np.linspace(START, END, 241)
    rise = PLAN.upper_floor - PLAN.gallery
    height = PLAN.gallery
    for angle in angles:
        here = floor_under(passage, MIDDLE, angle, height + 1.5)
        assert -0.01 <= here - height <= 0.2, math.degrees(angle)
        height = here
    assert height - PLAN.gallery == pytest.approx(rise, abs=0.01)


def test_no_gallery_window_opens_into_the_low_end_of_the_stair():
    flight = (START + HALF, END - HALF)
    for window in PLAN.windows():
        reach = math.asin(window.width / 2 / PLAN.r_in)
        for angle in np.linspace(window.angle - reach, window.angle + reach, 9):
            if START - HALF <= angle <= END + HALF:
                along = min(1.0, max(0.0, (angle - flight[0]) / (flight[1] - flight[0])))
                assert PLAN.gallery + (PLAN.upper_floor - PLAN.gallery) * along >= window.head + 0.3, math.degrees(window.angle)


def test_no_arrow_slit_of_the_upper_stage_cuts_into_the_passage(passage):
    half = math.asin(UPPER_SPLAY_WIDTH / 2 / PLAN.r_in)
    sill, head = PLAN.upper_splay
    for slit in PLAN.upper_slits():
        for angle in np.linspace(slit - half, slit + half, 7):
            if START - HALF < angle < END + HALF:
                floor = floor_under(passage, MIDDLE, angle, PLAN.upper_floor + 1.5)
                ceiling = floor + first_seen(passage, polar(MIDDLE, angle, floor + 0.5), np.array([0.0, 1.0, 0.0])) + 0.5
                assert ceiling <= sill or floor >= head, math.degrees(slit)
