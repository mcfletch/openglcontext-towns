"""The mirror image of a model keeps its faces facing out."""
import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.modelops import mirror_model
from openglcontext_towns.heroes.model import build_model


def lopsided(frame: Frame) -> None:
    frame.box('marble_white', np.array([1.0, 0.0, 0.0]), np.eye(3), (2.0, 3.0, 1.0))
    frame.quad('marble_white', (4.0, 0.0, 0.0), (6.0, 0.0, 0.0), (6.0, 2.0, 0.0), (4.0, 2.0, 0.0))


def facing(model, level=0):
    """The share of triangles whose geometric normal agrees with the vertex normals."""
    agree = total = 0
    for primitive in model.levels[level].primitives:
        p = np.asarray(primitive.positions, dtype='f8')
        n = np.asarray(primitive.attributes['NORMAL'], dtype='f8')
        tri = np.asarray(primitive.indices).reshape(-1, 3)
        geometric = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        vertex = n[tri].sum(axis=1)
        agree += int(np.sum(np.einsum('ij,ij->i', geometric, vertex) > 0))
        total += len(tri)
    return agree / total


class TestMirrorModel:
    def test_positions_are_reflected_and_the_bounds_flip(self, hero_lib):
        model = build_model(hero_lib, 'lopsided', lopsided, levels=(0, 1))
        mirror = mirror_model(model)
        low, high = model.bounds()
        mlow, mhigh = mirror.bounds()
        assert (mlow[0], mhigh[0]) == (-high[0], -low[0])
        assert (mlow[1], mhigh[1]) == (low[1], high[1])

    def test_the_faces_still_face_out(self, hero_lib):
        model = build_model(hero_lib, 'lopsided', lopsided, levels=(0, 1))
        assert facing(model) == 1.0
        assert facing(mirror_model(model)) == 1.0

    def test_the_triangle_count_and_levels_are_kept(self, hero_lib):
        model = build_model(hero_lib, 'lopsided', lopsided, levels=(0, 1))
        mirror = mirror_model(model)
        assert len(mirror.levels) == 2
        assert [mirror.triangles(k) for k in range(2)] == [model.triangles(k) for k in range(2)]

    def test_mirroring_twice_gives_the_original_positions(self, hero_lib):
        model = build_model(hero_lib, 'lopsided', lopsided, levels=(0,))
        again = mirror_model(mirror_model(model))
        for a, b in zip(model.levels[0].primitives, again.levels[0].primitives, strict=True):
            assert np.allclose(np.asarray(a.positions), np.asarray(b.positions))
            assert np.array_equal(np.asarray(a.indices), np.asarray(b.indices))
