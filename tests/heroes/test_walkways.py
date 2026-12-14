"""A walker passes through the tavern's open doorways: nothing built stands across them."""
import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import polar
from openglcontext_towns.heroes.tavern import annex, annex_inside, hearth, inside, standin
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.heroes.tavern.tower import build_exterior
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

PLAN = TavernPlan()


@pytest.fixture(scope='module')
def walls(hero_lib):
    """The corners of every triangle of the tower and the annex, inside and out, shaped (n, 3, 3)."""
    frame = Frame(MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=50.0), (0.0, 0.0, 0.0), 0.0, None)
    build_exterior(frame, PLAN, Stream(7, 'ext'))
    annex.build_annex_exterior(frame, Stream(7, 'annex'))
    inside.build_shell(frame, PLAN, Stream(7, 'in'))
    annex_inside.build_annex_interior(frame, Stream(7, 'annex-in'))
    return np.concatenate([np.concatenate(b.positions)[np.concatenate(b.indices).reshape(-1, 3)] for b in frame.mesh.chunks.values()])


def crossed(triangles, start, end):
    """The distances from ``start``, along the straight line to ``end``, at which it passes through a triangle."""
    ray = end - start
    length = float(np.linalg.norm(ray))
    direction = ray / length
    a = triangles[:, 0]
    e1, e2 = triangles[:, 1] - a, triangles[:, 2] - a
    p = np.cross(direction, e2)
    det = np.einsum('ij,ij->i', e1, p)
    live = np.abs(det) > 1e-9
    t0 = start - a[live]
    u = np.einsum('ij,ij->i', t0, p[live]) / det[live]
    q = np.cross(t0, e1[live])
    v = q @ direction / det[live]
    t = np.einsum('ij,ij->i', e2[live], q) / det[live]
    hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= length)
    return np.sort(t[hit])


@pytest.mark.parametrize('name, angle', [('front door', 0.0), ('passage to the annex', PLAN.passage)])
def test_nothing_stands_across_the_doorway(walls, name, angle):
    radial = np.array([math.sin(angle), 0.0, math.cos(angle)])
    across = np.array([math.cos(angle), 0.0, -math.sin(angle)])
    blocked = []
    for height in (0.2, 0.4, 1.0, 1.7):
        for side in (-0.4, 0.05, 0.4):
            offset = across * side + np.array([0.0, height, 0.0])
            start, end = radial * (PLAN.r_in - 0.6) + offset, radial * (PLAN.r_out + 1.2) + offset
            blocked += [(height, side, round(PLAN.r_in - 0.6 + float(t), 2)) for t in crossed(walls, start, end)]
    assert not blocked, name


@pytest.fixture(scope='module', params=['near', 'far'])
def bar(request, hero_lib):
    """The corners of every triangle of the counter, as built close to and as it stands in the distant stand-in."""
    frame = Frame(MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=50.0), (0.0, 0.0, 0.0), 0.0, None)
    if request.param == 'near':
        hearth.build_bar(frame, PLAN, Stream(7, 'bar'))
    else:
        standin.build_standin(frame, PLAN)
    return np.concatenate([np.concatenate(b.positions)[np.concatenate(b.indices).reshape(-1, 3)] for b in frame.mesh.chunks.values()])


@pytest.mark.parametrize('end', [-1.0, 1.0])
def test_each_end_of_the_bar_is_open_only_at_the_staffs_flap(bar, end):
    def met(z):
        start = np.array([end * (PLAN.stadium[0] + 0.5), 0.5, z])
        return len(crossed(bar, start, np.array([end * 2.5, 0.5, z]))) > 0
    assert not met(0.0)
    assert all(met(z) for z in (-1.8, -1.2, -0.7, 0.7, 1.2, 1.8))


def shows_a_floor(triangles, x, z):
    """Whether looking down from head height at ``(x, z)`` finds, at floor level, a surface that faces up."""
    a = triangles[:, 0]
    e1, e2 = triangles[:, 1] - a, triangles[:, 2] - a
    down = np.array([0.0, -1.0, 0.0])
    p = np.cross(down, e2)
    det = np.einsum('ij,ij->i', e1, p)
    # a positive determinant is a triangle wound to face the viewer; the others are culled
    live = det > 1e-9
    t0 = np.array([x, 1.0, z]) - a[live]
    u = np.einsum('ij,ij->i', t0, p[live]) / det[live]
    q = np.cross(t0, e1[live])
    v = q @ down / det[live]
    t = np.einsum('ij,ij->i', e2[live], q) / det[live]
    hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (np.abs(t - 1.0) <= 0.04)
    return bool(hit.any())


def test_the_passage_to_the_annex_is_floored_all_the_way_through(walls):
    gaps = [round(float(r), 2) for r in np.arange(PLAN.r_in - 0.4, PLAN.r_out + 0.8, 0.02)
            for side in (-0.5, 0.13, 0.5) if not shows_a_floor(walls, float(r), side)]
    assert gaps == []


STAIR_FOOT_EDGE, STAIR_HEAD_EDGE = PLAN.stair[0] - 0.02, PLAN.stair[1]
STAIR_INNER = PLAN.column_ring - 0.2


def met_across(walls, radius, edge, side, height):
    """Whether a walker on the gallery meets something ``height`` over its floor going past ``edge`` from ``side`` (-1 or 1, in angle)."""
    start = polar(radius, edge + side * 0.4 / radius, PLAN.gallery + height)
    end = polar(radius, edge - side * 0.1 / radius, PLAN.gallery + height)
    return len(crossed(walls, start, end)) > 0


@pytest.mark.parametrize('edge, side, outer', [(STAIR_FOOT_EDGE, -1, PLAN.r_in), (STAIR_HEAD_EDGE, 1, STAIR_INNER)],
                         ids=['over the foot of the stair', 'beside the head of the stair'])
def test_the_gallery_is_railed_where_its_floor_ends(walls, edge, side, outer):
    radii = np.arange(PLAN.gallery_in + 0.1, outer - 0.12, 0.01)
    assert all(met_across(walls, float(r), edge, side, PLAN.rail - 0.02) for r in radii), 'the hand rail has a break'
    posts = [float(r) for r in radii if met_across(walls, float(r), edge, side, 0.55)]
    openings = np.diff([radii[0], *posts, radii[-1]])
    assert openings.max() <= 0.22, 'there is room to pass between the uprights'


def test_the_head_of_the_stair_is_open_and_floored_onto_the_gallery(walls):
    for radius in np.arange(STAIR_INNER + 0.5, PLAN.r_in - 0.25, 0.2):
        for height in (0.4, 1.0, 1.7):
            assert not met_across(walls, float(radius), STAIR_HEAD_EDGE, 1, height), (radius, height)
        for past in np.arange(-0.03, 0.05, 0.005):
            top = polar(float(radius), STAIR_HEAD_EDGE + float(past), PLAN.gallery + 0.3)
            hits = crossed(walls, top, top - np.array([0.0, 0.6, 0.0]))
            assert len(hits) and hits[0] == pytest.approx(0.3, abs=0.02), (radius, past)
