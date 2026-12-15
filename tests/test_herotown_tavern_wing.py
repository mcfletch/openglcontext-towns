"""The tavern's wing seen from outside: a window looks into a dark room, not through to what is behind the building."""
import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.tavern import annex
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream


def facing_triangles(mesh):
    """The triangles (n, 3, 3) of what is opaque."""
    out = []
    for primitive in mesh.mesh('wing').primitives:
        if not primitive.extras['material'].startswith('glass'):
            out.append(primitive.positions[primitive.indices.reshape(-1, 3)])
    return np.concatenate(out).astype('f8')


def first_front_face(triangles, start, direction):
    """How far along the ray from ``start`` the first triangle facing it is, or None."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    e1, e2 = b - a, c - a
    p = np.cross(direction, e2)
    det = np.sum(e1 * p, axis=1)          # positive for a face turned toward the ray
    det = np.where(np.abs(det) > 1e-9, det, np.nan)     # a face edge on to the ray is not met
    with np.errstate(invalid='ignore'):
        t_vec = start - a
        u = np.sum(t_vec * p, axis=1) / det
        q = np.cross(t_vec, e1)
        v = (q @ direction) / det
        t = np.sum(e2 * q, axis=1) / det
    with np.errstate(invalid='ignore'):
        hit = (det > 1e-9) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6) & (t > 0.0)
    return float(t[hit].min()) if hit.any() else None


def test_every_window_of_the_wing_has_a_dark_room_behind_it(hero_lib):
    mesh = MeshBuilder({name: hero_lib[name] for name in hero_lib._materials}, cell=4.0)
    annex.build_annex_exterior(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0), Stream(7, 'annex'))
    triangles = facing_triangles(mesh)
    windows = list(annex.window_openings())
    assert len(windows) >= 8
    for name, wall, o in windows:
        glass = np.array(wall.at((o.s0 + o.s1) / 2.0 + 0.11, (o.t0 + o.t1) / 2.0 + 0.09, 0.0), dtype='f8')
        normal = np.array(wall.normal, dtype='f8')
        for slant in (0.0, 0.6, -0.6):
            direction = -normal + slant * np.array(wall.right, dtype='f8')
            direction /= np.linalg.norm(direction)
            start = glass - direction / float(-direction @ normal)      # a metre out from the wall, aimed at the glass
            reach = first_front_face(triangles, start, direction)
            assert reach is not None and reach < 2.5, (name, o.s0, o.t0, slant, reach)
