"""The lights of the gate lane, placed where the lit things were drawn."""
import numpy as np
import pytest

from openglcontext_towns.herotown.gatelane.lights import Glow, glow_lights


def _quad(x, y, z, size=0.2):
    return np.array([[x, y, z], [x + size, y, z], [x + size, y + size, z], [x, y + size, z]], 'f4')


def _triangles(quads):
    positions = np.concatenate(quads)
    normals = np.tile(np.array([0.0, 0.0, 1.0], 'f4'), (len(positions), 1))
    indices = np.concatenate([np.array([0, 1, 2, 0, 2, 3]) + 4 * k for k in range(len(quads))])
    return positions, normals, indices


def test_each_lit_thing_gets_one_light_standing_off_its_face():
    positions, normals, indices = _triangles([_quad(0.0, 1.0, 0.0), _quad(0.25, 1.0, 0.0), _quad(10.0, 1.0, 0.0)])
    lights = glow_lights(positions, normals, indices, Glow((1.0, 0.6, 0.3), 8.0, 6.0, stand=0.3, cell=1.2))
    assert len(lights) == 2
    first = min(lights, key=lambda light: light.position[0])
    assert first.position == pytest.approx((0.225, 1.1, 0.3), abs=0.06)
    assert first.color == (1.0, 0.6, 0.3) and first.range == 6.0


def test_a_larger_lit_face_shines_brighter_up_to_a_limit():
    one = glow_lights(*_triangles([_quad(0.0, 1.0, 0.0, 0.3)]), Glow((1.0, 0.6, 0.3), 8.0, 6.0))
    many = glow_lights(*_triangles([_quad(0.0, 1.0, 0.0, 1.0)]), Glow((1.0, 0.6, 0.3), 8.0, 6.0))
    assert one[0].intensity < many[0].intensity <= 16.0


def test_nothing_lit_is_no_light():
    empty = np.zeros((0, 3), 'f4')
    assert glow_lights(empty, empty, np.zeros(0, 'u4'), Glow((1.0, 1.0, 1.0), 1.0, 1.0)) == []
