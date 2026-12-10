"""A walker passes through the tavern's open doorways: nothing built stands across them."""
import math

import numpy as np
import pytest

from opengl_towns.frame import Frame
from opengl_towns.heroes.tavern import annex, annex_inside, hearth, inside, standin
from opengl_towns.heroes.tavern.plan import TavernPlan
from opengl_towns.heroes.tavern.tower import build_exterior
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.rng import Stream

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
