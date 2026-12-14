"""The rubble picture under the close wall's limewash."""
import numpy as np

from openglcontext_towns.heroes.artwork_rubble import rubble

SIDE = 128


def test_the_rubble_has_stones_and_joints():
    picture = rubble(SIDE)
    assert picture.colour.shape == (SIDE, SIDE, 3) and picture.height.shape == (SIDE, SIDE)
    assert np.ptp(picture.height) > 0.5 and np.std(picture.colour) > 0.05


def test_the_rubble_is_drawn_the_same_each_time():
    assert np.array_equal(rubble(SIDE).height, rubble(SIDE).height)

