"""A curved wall that is part relief and part flat is one surface: its pieces share their edges, so no sky shows between them."""
import math
from collections import Counter

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import arc_gap, ring_face
from openglcontext_towns.heroes.stonework import stone_relief
from openglcontext_towns.meshbuilder import MeshBuilder

RADIUS = 9.5


def frame_for(lib):
    return Frame(MeshBuilder({n: lib[n] for n in lib._materials}, cell=50.0), (0.0, 0.0, 0.0), 0.0, None)


def edge_uses(frame):
    """How many triangles use each edge of the mesh, an edge being its two ends to the tenth of a millimetre."""
    uses: Counter = Counter()
    for chunk in frame.mesh.chunks.values():
        positions = np.concatenate(chunk.positions)
        for corners in positions[np.concatenate(chunk.indices).reshape(-1, 3)]:
            ends = [tuple(np.round(p, 4) + 0.0) for p in corners]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                uses[frozenset((ends[a], ends[b]))] += 1
    return uses


def open_edges_inside(frame, y0, y1, a0, a1):
    """The edges only one triangle has that do not lie on the rim of the face."""
    out = []
    for edge, count in edge_uses(frame).items():
        if count != 1 or len(edge) < 2:
            continue
        p, q = (np.array(v) for v in edge)
        angles = [math.atan2(v[0], v[2]) for v in (p, q)]
        on_foot_or_head = any(abs(p[1] - y) < 1e-3 and abs(q[1] - y) < 1e-3 for y in (y0, y1))
        on_side = any(all(abs(v - a) < 1e-4 for v in angles) for a in (a0, a1))
        if not on_foot_or_head and not on_side:
            out.append((tuple(p.round(3)), tuple(q.round(3))))
    return out


@pytest.mark.parametrize('outward', [False, True], ids=['inside wall', 'outside wall'])
def test_the_relief_meets_the_flat_wall_above_and_below_it(hero_lib, outward):
    frame = frame_for(hero_lib)
    a0, a1 = 0.2, 0.2 + math.radians(30.0)
    ring_face(frame, 'fieldstone', RADIUS, RADIUS, 0.0, 6.0, outward=outward, a0=a0, a1=a1, step=math.radians(3.0),
              relief=stone_relief(), relief_between=(1.0, 4.0))
    assert open_edges_inside(frame, 0.0, 6.0, a0, a1) == []


def test_the_relief_meets_itself_where_the_wall_changes_material(hero_lib):
    frame = frame_for(hero_lib)
    a0, a1 = 0.2, 0.2 + math.radians(30.0)
    ring_face(frame, lambda angle, y: 'fieldstone_sooted' if y > 2.77 else 'fieldstone', RADIUS, RADIUS, 0.0, 6.0, outward=False,
              a0=a0, a1=a1, step=math.radians(3.0), rows=[2.77], relief=stone_relief(), relief_between=(1.0, 4.0))
    assert open_edges_inside(frame, 0.0, 6.0, a0, a1) == []


def test_nothing_shows_between_the_wall_and_the_foot_and_head_of_an_opening(hero_lib):
    """The sill and the soffit of a window run straight across several of the wall's columns."""
    frame = frame_for(hero_lib)
    window = arc_gap(0.45, 1.5, RADIUS, 2.0, 3.5)
    ring_face(frame, 'fieldstone', RADIUS, RADIUS, 0.0, 6.0, [window], outward=False, a0=0.2, a1=0.7, step=math.radians(3.0),
              relief=stone_relief(), relief_between=(1.0, 4.0))
    corners = np.concatenate([np.concatenate(c.positions) for c in frame.mesh.chunks.values()])
    angles = np.arctan2(corners[:, 0], corners[:, 2])
    for y in (window.y0, window.y1):
        rim = (np.abs(corners[:, 1] - y) < 1e-4) & (angles >= window.a0 - 1e-6) & (angles <= window.a1 + 1e-6)
        radius = np.hypot(corners[rim, 0], corners[rim, 2])
        assert rim.sum() > 2
        # the rim is on the circle at its ends and, between them, no further off it than the timber casing covers
        assert np.abs(radius - RADIUS).max() <= 0.035
