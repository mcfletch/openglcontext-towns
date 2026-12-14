"""Furniture standing on a floor of the tavern is clear of the walls, their timbers, the posts, the columns and the bar."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.tavern import annex_inside, hearth, inside, upstairs
from openglcontext_towns.heroes.tavern.annex import Annex
from openglcontext_towns.heroes.tavern.layout import layout
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

PLAN = TavernPlan()
#: How deep a piece may reach into the structure before it counts, in metres.
TOLERANCE = 0.05
#: Pieces that hang on a wall or from a beam, or lie on the floor, and so touch the structure by design.
FIXED = ('tapestry_', 'curtain_', 'wall_', 'iron_hooks', 'sconce', 'candle_arm', 'rug_', 'lantern_hanging', 'chandelier', 'pot_rack',
         'fireback', 'firedogs')


@pytest.fixture(scope='module')
def structure(hero_lib):
    """Every triangle of the tavern's inside, as an (n, 3, 3) array."""
    frame = Frame(MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=50.0), (0, 0, 0), 0.0, None)
    inside.build_shell(frame, PLAN, Stream(7, 'in'))
    upstairs.build_upstairs(frame, PLAN, Stream(7, 'up'))
    annex_inside.build_annex_interior(frame, Stream(7, 'annex-in'))
    hearth.build_bar(frame, PLAN, Stream(7, 'bar'))
    return np.concatenate([np.concatenate(c.positions)[np.concatenate(c.indices).reshape(-1, 3)] for c in frame.mesh.chunks.values()])


def meeting(triangles: np.ndarray, half: np.ndarray) -> int:
    """How many of ``triangles`` meet the box of half-size ``half`` about the origin, by the separating axis test."""
    t = triangles[np.all((triangles.min(1) <= half) & (triangles.max(1) >= -half), axis=1)]
    if not len(t):
        return 0
    edges = [t[:, 1] - t[:, 0], t[:, 2] - t[:, 1], t[:, 0] - t[:, 2]]
    hit = np.ones(len(t), bool)
    for edge in edges:
        for axis in np.eye(3):
            normal = np.cross(axis, edge)
            along = np.einsum('ij,ikj->ik', normal, t)
            reach = np.abs(normal) @ half
            hit &= ~((along.min(1) > reach) | (along.max(1) < -reach))
    normal = np.cross(edges[0], edges[1])
    hit &= np.abs(np.einsum('ij,ij->i', normal, t[:, 0])) <= np.abs(normal) @ half
    return int(hit.sum())


@pytest.mark.parametrize('room', ['common', 'kitchen', 'alcove', 'gallery', 'upstairs', 'annex'])
def test_no_piece_of_furniture_stands_in_the_structure(hero_lib, structure, room):
    models = {}
    clashes = []
    for item in layout(PLAN):
        if item.room != room or item.name.startswith(FIXED):
            continue
        if item.name not in models:
            models[item.name] = furnishing_model(hero_lib, item.name)
        low, high = models[item.name].bounds()
        half = (high - low) / 2.0 - np.array([TOLERANCE, TOLERANCE, TOLERANCE])
        if np.any(half <= 0.02):
            continue
        c, s = math.cos(item.yaw), math.sin(item.yaw)
        turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        middle = (low + high) / 2.0 + np.array([0.0, 0.02, 0.0])
        centre = turn @ middle + np.array([item.x, item.y, item.z])
        if meeting((structure - centre) @ turn, half):
            clashes.append((item.name, round(item.x, 2), round(item.z, 2)))
    assert clashes == []


def test_the_candle_arm_of_each_private_room_is_fixed_to_its_wall(hero_lib):
    low, _ = furnishing_model(hero_lib, 'candle_arm').bounds()
    arms = [p for p in layout(PLAN) if p.name == 'candle_arm' and p.room == 'annex']
    assert len(arms) == 2
    for arm, (_, _, z0, z1) in zip(sorted(arms, key=lambda p: -p.z), Annex.rooms()):
        wall = z1 if arm.z > 0 else z0
        back = abs(arm.z) - low[2]
        assert abs(wall) - 0.16 <= back <= abs(wall) - 0.08
